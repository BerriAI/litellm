//! A virtual key, the team, project, membership and user a caller belongs to, and the end user a
//! request names, read through the auth cache like the proxy's `get_key_object` and its siblings:
//! the cache, then the database on a miss, which caches the row in the shape every pod reads, for
//! every pod when the cache has the shared Redis attached. Nothing guards that write against an
//! eviction that lands during the database read. A user is the one row written here: a sign-in
//! links its SSO id, fills its email and under `user_id_upsert` creates it, like
//! `get_user_object`, through the repository Python writes through. Authentication only reads
//! the user (`found`), and the sign-in is made (`signed_in`) once the request is certain to be
//! served here.

use std::{
    future::Future,
    sync::Arc,
    time::{Duration, SystemTime},
};

use litellm_auth_store::{
    AliasMatch, AppDefinitionDatabase, EndUserDatabase, Error, KeyDatabase, OrganizationDatabase,
    ProjectDatabase, SignedIn, TeamDatabase, TeamMembershipDatabase, UserDatabase,
};
use litellm_gateway_auth_core::{KeyHash, authn::jwt::MappedClaim};
use litellm_redis_store::{
    FromValue, IntoValue,
    auth_cache::{
        AppDefinitionEntry, AuthCache, AuthObject, EndUserEntry, KeyEntry, OrganizationEntry,
        ProjectEntry, RestrictedEndUsers, Settings, TagNames, TeamEntry, TeamMembershipEntry,
        TeamMembershipReservation, UserEntry,
    },
};
use litellm_repositories::{
    ConfigRepository, Database, EndUserRepository, Inserted, JwtKeyMappingRepository,
    KeyRepository, NewUserDefaults, ObjectPermissionRepository, OrganizationRepository,
    ProjectRepository, Side, SignIn, TagRepository, TeamMembershipRepository, TeamRepository,
    UserRepository,
};
use serde_json::Value;
use tokio::sync::Mutex;

const ORG_CACHE_TTL: Duration = Duration::from_secs(5);

/// How long Python waits before it asks again whether a user may take an email, its
/// `db_cache_expiry`.
const EMAIL_BACKFILL_TTL: Duration = Duration::from_secs(5);

/// How many of those answers Python remembers, the size of its `email_in_use_checked_at`.
const EMAIL_BACKFILLS_KEPT: u64 = 1000;

/// `END_USER_RESTRICTED_REGISTRY_MAX_SIZE`.
const RESTRICTED_IDS_MAX: usize = 5000;
/// `TAG_REGISTRY_MAX_SIZE`.
const TAG_NAMES_MAX: usize = 5000;
/// `AI_TOOL_TAG_PREFIX`.
const AI_TOOL_TAG_PREFIX: &str = "LITELLM_AI_TOOL:";
/// `REGISTRY_ERROR_NEGATIVE_CACHE_TTL`.
const REGISTRY_ERROR_TTL: Duration = Duration::from_secs(30);
/// How long `bounded_db_lookup` gives an auth read, the default of
/// `PROXY_DB_LOOKUP_DEADLINE_SECONDS`, a variable the gateway does not read yet.
const LOOKUP_DEADLINE: Duration = Duration::from_secs(10);

pub struct AuthStore {
    cache: Arc<AuthCache>,
    keys: KeyDatabase,
    teams: TeamDatabase,
    organizations: OrganizationDatabase,
    projects: ProjectDatabase,
    memberships: TeamMembershipDatabase,
    users: UserDatabase,
    mappings: JwtKeyMappingRepository,
    /// The users and emails a backfill was tried for within [`EMAIL_BACKFILL_TTL`].
    email_backfills_tried: moka::future::Cache<(String, String), ()>,
    end_users: EndUserDatabase,
    apps: AppDefinitionDatabase,
    /// Lets one request at a time load the restricted end-user ids (`_END_USER_REGISTRY_LOAD_LOCK`).
    restricted_ids_loading: Mutex<()>,
    tags: TagRepository,
    /// Lets one request at a time load the tag names (`_TAG_REGISTRY_LOAD_LOCK`).
    tag_names_loading: Mutex<()>,
    lookup_deadline: Duration,
}

/// What the store read of an end user.
pub enum EndUserRead {
    Row(Box<EndUserEntry>),
    /// No row, or a row that restricts nothing.
    NoRow,
    /// The database did not give the row.
    Unread(litellm_gateway_auth_core::Error),
}

impl AuthStore {
    /// The store over `database`, with a repository for each object it reads.
    pub fn new(cache: Arc<AuthCache>, database: Database) -> Self {
        let object_permissions = Arc::new(ObjectPermissionRepository::new(database.clone()));
        Self {
            cache,
            keys: KeyDatabase::new(
                Arc::new(KeyRepository::new(database.clone())),
                object_permissions.clone(),
            ),
            teams: TeamDatabase::new(
                Arc::new(TeamRepository::new(database.clone())),
                object_permissions,
            ),
            projects: ProjectDatabase::new(Arc::new(ProjectRepository::new(database.clone()))),
            organizations: OrganizationDatabase::new(Arc::new(OrganizationRepository::new(
                database.clone(),
            ))),
            memberships: TeamMembershipDatabase::new(Arc::new(TeamMembershipRepository::new(
                database.clone(),
            ))),
            users: UserDatabase::new(Arc::new(UserRepository::new(database.clone()))),
            mappings: JwtKeyMappingRepository::new(database.clone()),
            email_backfills_tried: moka::future::Cache::builder()
                .max_capacity(EMAIL_BACKFILLS_KEPT)
                .time_to_live(EMAIL_BACKFILL_TTL)
                .build(),
            apps: AppDefinitionDatabase::new(Arc::new(ConfigRepository::new(database.clone()))),
            tags: TagRepository::new(database.clone()),
            tag_names_loading: Mutex::new(()),
            end_users: EndUserDatabase::new(Arc::new(EndUserRepository::new(database))),
            restricted_ids_loading: Mutex::new(()),
            lookup_deadline: LOOKUP_DEADLINE,
        }
    }

    #[cfg(test)]
    fn with_lookup_deadline(self, lookup_deadline: Duration) -> Self {
        Self {
            lookup_deadline,
            ..self
        }
    }

    /// The key the cache holds for `hash`.
    pub async fn find_cached_key(&self, hash: &KeyHash) -> Option<KeyEntry> {
        self.read(&object(hash)).await
    }

    /// A cache that fails and an entry that does not decode are both a miss, as they are to
    /// `UserApiKeyCache`.
    async fn read<T: FromValue>(&self, object: &AuthObject) -> Option<T> {
        let cached = self
            .cache
            .get(None, object)
            .await
            .inspect_err(|error| {
                tracing::warn!(
                    error = %litellm_error::Report::new(error),
                    key = object.key(),
                    "an object was not read from the auth cache"
                );
            })
            .ok()
            .flatten()?;
        T::from_value(&cached)
            .inspect_err(|error| {
                tracing::warn!(
                    error = %litellm_error::Report::new(error),
                    key = object.key(),
                    "a cached object does not decode and is read as a miss"
                );
            })
            .ok()
    }

    /// Cached for `ttl`, or for the cache's own TTL, as `get_management_object_ttl` names
    /// `default_in_memory_ttl`.
    async fn write(&self, object: &AuthObject, value: impl IntoValue, ttl: Option<Duration>) {
        if let Err(error) = self.cache.set(None, object, value.into_value(), ttl).await {
            tracing::warn!(
                error = %litellm_error::Report::new(&error),
                key = object.key(),
                "an object was not cached"
            );
        }
    }

    /// The key the database holds for `hash`, cached for the cache's own TTL, as
    /// `get_management_object_ttl` names `default_in_memory_ttl`. A key the cache did not take is
    /// returned all the same.
    pub async fn loaded(&self, hash: &KeyHash) -> Result<Option<KeyEntry>, Error> {
        let Some(key) = Box::pin(self.keys.read(hash, Side::Read)).await? else {
            return Ok(None);
        };
        self.write(&object(hash), key.clone(), None).await;
        Ok(Some(key))
    }

    /// `_resize_the_auth_cache` on a reload: `entries` in each partition from the next write on,
    /// with the TTL startup set kept.
    pub(crate) fn resize(&self, entries: usize) {
        self.cache.reconfigure(Settings {
            memory_entries: entries,
            ..self.cache.settings()
        });
    }

    /// `get_team_object`: the cached team, else the database's, cached with `last_refreshed_at`
    /// set to the read time, like `cache_team_object`.
    pub async fn find_team(&self, team_id: &str) -> Result<Option<TeamEntry>, Error> {
        let object = AuthObject::Team(team_id.to_owned());
        if let Some(team) = self.read(&object).await {
            return Ok(Some(team));
        }
        let Some(team) = self
            .teams
            .find_with_object_permission(team_id, Side::Read)
            .await?
        else {
            return Ok(None);
        };
        let team = TeamEntry {
            last_refreshed_at: Some(now()),
            ..team
        };
        self.write(&object, team.clone(), None).await;
        Ok(Some(team))
    }

    /// `get_project_object`: the cached project, else the database's, cached with
    /// `last_refreshed_at` set to the read time, like `get_project_object`.
    pub async fn find_project(&self, project_id: &str) -> Result<Option<ProjectEntry>, Error> {
        let object = AuthObject::Project(project_id.to_owned());
        if let Some(project) = self.read(&object).await {
            return Ok(Some(project));
        }
        let Some(project) = self.projects.find_project(project_id).await? else {
            return Ok(None);
        };
        let project = ProjectEntry {
            last_refreshed_at: Some(now()),
            ..project
        };
        self.write(&object, project.clone(), None).await;
        Ok(Some(project))
    }

    /// `get_team_object_by_alias`: the team cached under the alias, else the one row the database
    /// holds with it, cached under the alias and the team's id.
    pub async fn find_team_by_alias(&self, alias: &str) -> Result<AliasMatch<TeamEntry>, Error> {
        let object = AuthObject::TeamAlias(alias.to_owned());
        if let Some(team) = self.read(&object).await {
            return Ok(AliasMatch::Found(team));
        }
        let found = self.teams.find_team_by_alias(alias).await?;
        let AliasMatch::Found(team) = &found else {
            return Ok(found);
        };
        self.write(&object, team.clone(), None).await;
        self.write(&AuthObject::Team(team.team_id.clone()), team.clone(), None)
            .await;
        Ok(found)
    }

    /// The budget-inclusive organization from the cache or the database, cached only when found.
    pub async fn find_org(
        &self,
        organization_id: &str,
    ) -> Result<Option<OrganizationEntry>, Error> {
        let object = AuthObject::OrgWithBudget(organization_id.to_owned());
        if let Some(org) = self.read(&object).await {
            return Ok(Some(org));
        }
        let read = self.organizations.find_organization(organization_id, true);
        let org =
            litellm_db::within(Some(self.lookup_deadline), async { Ok(read.await) }).await??;
        if let Some(org) = &org {
            self.write(&object, org.clone(), Some(ORG_CACHE_TTL)).await;
        }
        Ok(org)
    }

    /// `get_team_membership`: the cached membership, or the cached word that there is none, else
    /// the database's answer, cached either way.
    pub async fn find_team_membership(
        &self,
        user_id: &str,
        team_id: &str,
    ) -> Result<Option<TeamMembershipEntry>, Error> {
        let object = AuthObject::TeamMembershipReservation {
            user_id: user_id.to_owned(),
            team_id: team_id.to_owned(),
        };
        match self.read(&object).await {
            Some(TeamMembershipReservation::Member(membership)) => return Ok(Some(*membership)),
            Some(TeamMembershipReservation::NotMember) => return Ok(None),
            None => {}
        }
        let membership = self
            .memberships
            .find_team_membership(user_id, team_id, Side::Read)
            .await?;
        let cached = membership
            .clone()
            .map_or(TeamMembershipReservation::NotMember, |membership| {
                TeamMembershipReservation::Member(Box::new(membership))
            });
        self.write(&object, cached, None).await;
        Ok(membership)
    }

    /// The user a sign-in names, read like `get_user_object` and with nothing written: the
    /// one cached under the id the sign-in names, else the one the database resolves the sign-in
    /// to. A user the sign-in would write to is not cached, so the write is still made by the
    /// pod that makes the sign-in, Python or [`Self::signed_in`].
    pub async fn find_sign_in_user(&self, sign_in: &SignIn) -> Result<Found, Error> {
        let object = AuthObject::User(sign_in.user_id.clone());
        if let Some(user) = self.read::<UserEntry>(&object).await {
            return Ok(match self.owes_email(&user, sign_in) {
                true => Found::Owing(user),
                false => Found::Settled(user),
            });
        }
        let Some(user) = self.users.find_by_sign_in(sign_in, Side::Read).await? else {
            return Ok(Found::Absent);
        };
        if owes_link(&user, sign_in) || self.owes_email(&user, sign_in) {
            return Ok(Found::Owing(user));
        }
        self.write(&object, user.clone(), None).await;
        Ok(Found::Settled(user))
    }

    /// Whether the sign-in carries an email `user` lacks and has not been asked about within
    /// [`EMAIL_BACKFILL_TTL`].
    fn owes_email(&self, user: &UserEntry, sign_in: &SignIn) -> bool {
        sign_in.user_email.as_deref().is_some_and(|email| {
            user.user_email.is_none()
                && !self
                    .email_backfills_tried
                    .contains_key(&backfill_key(user, email))
        })
    }

    /// `get_user_object`: the user cached under the id the sign-in names, else the one the
    /// database resolves the sign-in to, by id, then SSO id, then email, with its SSO id linked,
    /// else under `upsert` the one it creates. Either is given the sign-in's email when it has
    /// none, and a user from the database is cached under the id the sign-in names, as the
    /// resolve read it. A sign-in that loses its insert to another gets the user that won.
    ///
    /// The insert stores no `default_internal_user_params`, since `admit` sends every request of
    /// a config that sets them to Python.
    pub async fn signed_in(
        &self,
        sign_in: &SignIn,
        upsert: bool,
    ) -> Result<Option<UserEntry>, Error> {
        Box::pin(self.find_or_create_user(&self.users, sign_in, upsert)).await
    }

    async fn find_or_create_user(
        &self,
        users: &UserDatabase,
        sign_in: &SignIn,
        upsert: bool,
    ) -> Result<Option<UserEntry>, Error> {
        let object = AuthObject::User(sign_in.user_id.clone());
        if let Some(user) = self.read::<UserEntry>(&object).await {
            return self.with_email(users, user, sign_in).await.map(Some);
        }
        let user = match users.sign_in(sign_in, Side::Read).await? {
            Some(SignedIn { user, .. }) => user,
            None if upsert => match users.insert(sign_in, &NewUserDefaults::default()).await? {
                Inserted::Created(user) | Inserted::Conflict(Some(user)) => user,
                Inserted::Conflict(None) => return Ok(None),
            },
            None => return Ok(None),
        };
        let user = self.with_email(users, user, sign_in).await?;
        self.write(&object, user.clone(), None).await;
        Ok(Some(user))
    }

    /// `_backfill_null_user_email`: a user with no email is given the sign-in's, unless another
    /// user holds it, and cached under its own id as stored. One user is asked about one email
    /// once per [`EMAIL_BACKFILL_TTL`], whatever the answer was.
    async fn with_email(
        &self,
        users: &UserDatabase,
        user: UserEntry,
        sign_in: &SignIn,
    ) -> Result<UserEntry, Error> {
        let Some(email) = sign_in.user_email.as_deref() else {
            return Ok(user);
        };
        if !self.owes_email(&user, sign_in) {
            return Ok(user);
        }
        self.email_backfills_tried
            .insert(backfill_key(&user, email), ())
            .await;
        let stored = users
            .backfill_email(&user.user_id, email, sign_in.links_any_user)
            .await?;
        let Some(stored) = stored else {
            return Ok(user);
        };
        let object = AuthObject::User(stored.user_id.clone());
        self.write(&object, stored.clone(), None).await;
        Ok(stored)
    }

    /// `get_end_user_object`: the cached end user, else no row for an id the restricted ids leave
    /// out, else the database's row, cached.
    ///
    /// An id the restricted ids leave out has no row or a row that restricts nothing, so a request
    /// that names such an end user costs no database read. A missing row is not cached, so a row
    /// created later is read on that end user's next request.
    pub async fn find_end_user(&self, end_user_id: &str) -> EndUserRead {
        let object = AuthObject::EndUser(end_user_id.to_owned());
        if let Some(end_user) = self.read::<EndUserEntry>(&object).await {
            return EndUserRead::Row(Box::new(end_user));
        }
        let restricted = self.restricted_ids().await;
        if restricted.is_some_and(|ids| !ids.iter().any(|id| id == end_user_id)) {
            return EndUserRead::NoRow;
        }
        let row = self.end_users.find_end_user(end_user_id);
        match self.bounded_db_lookup("end_user", row).await {
            Ok(Some(end_user)) => {
                self.write(&object, end_user.clone(), None).await;
                EndUserRead::Row(Box::new(end_user))
            }
            Ok(None) => EndUserRead::NoRow,
            Err(error) => EndUserRead::Unread(error),
        }
    }

    /// `AppStore.definition`: the cached customer app definition, else the database's, cached.
    /// `None` when the database did not give it.
    pub async fn app_definition(&self) -> Option<AppDefinitionEntry> {
        let object = AuthObject::CustomerAppDefinition;
        if let Some(definition) = self.read(&object).await {
            return Some(definition);
        }
        let definition = self
            .bounded_db_lookup("app_definition", self.apps.read())
            .await
            .ok()?;
        self.write(&object, definition.clone(), None).await;
        Some(definition)
    }

    /// `_load_end_user_restricted_registry`: the ids of the end users whose row restricts
    /// something, cached whole and loaded by one request at a time. `None` when there are more
    /// than the cache holds or the database did not list them in time, which the cache remembers
    /// too, so every end user is read by its id until that expires.
    async fn restricted_ids(&self) -> Option<Vec<String>> {
        let limit = i64::try_from(RESTRICTED_IDS_MAX + 1).unwrap_or(i64::MAX);
        self.load_registry::<RestrictedEndUsers>(
            &AuthObject::EndUserRestrictedRegistry,
            &self.restricted_ids_loading,
            RESTRICTED_IDS_MAX,
            self.bounded_db_lookup(
                "end_user_registry",
                self.end_users.find_restricted_ids(limit),
            ),
        )
        .await
    }

    /// Whether Python may hold a caller of `team_id`, and of `user_id` in it, to the budget of an
    /// AI tool (`ai_tool_budget_tags`): a tag named for the team, or for the user in it, has a
    /// row, whatever tool it is for. `true` too when the tag names could not all be listed.
    pub async fn has_ai_tool_tag(&self, team_id: &str, user_id: Option<&str>) -> bool {
        let limit = i64::try_from(TAG_NAMES_MAX + 1).unwrap_or(i64::MAX);
        let names = self
            .load_registry::<TagNames>(
                &AuthObject::TagRegistry,
                &self.tag_names_loading,
                TAG_NAMES_MAX,
                self.bounded_db_lookup("tag_registry", async {
                    Ok(self.tags.find_names(limit).await?)
                }),
            )
            .await;
        let team = format!(":team:{}", tag_component(team_id));
        let member = user_id.map(|user_id| format!("{team}:user:{}", tag_component(user_id)));
        names.is_none_or(|names| {
            names
                .iter()
                .filter(|name| name.starts_with(AI_TOOL_TAG_PREFIX))
                .any(|name| {
                    name.ends_with(&team)
                        || member.as_ref().is_some_and(|member| name.ends_with(member))
                })
        })
    }

    /// `_load_bounded_registry`: the ids `object` lists, from the cache or `listing`, cached whole
    /// and loaded by one request at a time. `None` when there are more than `max` or the listing
    /// failed, which the cache remembers too.
    async fn load_registry<T>(
        &self,
        object: &AuthObject,
        loading: &Mutex<()>,
        max: usize,
        listing: impl Future<Output = Result<Vec<String>, litellm_gateway_auth_core::Error>>,
    ) -> Option<Vec<String>>
    where
        T: Registry,
    {
        let cached = async || self.read::<T>(object).await.map(Registry::into_ids);
        if let Some(ids) = cached().await {
            return ids;
        }
        let _loading = match loading.try_lock() {
            Ok(loading) => loading,
            Err(_) => {
                let loading = loading.lock().await;
                if let Some(ids) = cached().await {
                    return ids;
                }
                loading
            }
        };
        let listed = listing.await;
        let ttl = listed.is_err().then_some(REGISTRY_ERROR_TTL);
        let ids = listed.ok().filter(|ids| ids.len() <= max);
        self.write(object, T::from_ids(ids.clone()), ttl).await;
        ids
    }

    /// `bounded_db_lookup`: `read`, or `None` when it fails or does not answer within the
    /// deadline, so a database that stalls holds no request, and no lock, longer than that.
    async fn bounded_db_lookup<T>(
        &self,
        lookup: &'static str,
        read: impl Future<Output = Result<T, Error>>,
    ) -> Result<T, litellm_gateway_auth_core::Error> {
        match tokio::time::timeout(self.lookup_deadline, read).await {
            Ok(Ok(read)) => Ok(read),
            Ok(Err(error)) => {
                tracing::warn!(
                    error = %litellm_error::Report::new(&error),
                    lookup,
                    "an auth object was not read from the database"
                );
                Err(super::database_failure(&error))
            }
            Err(_) => {
                tracing::warn!(
                    lookup,
                    deadline = ?self.lookup_deadline,
                    "the database did not answer an auth read in time"
                );
                Err(litellm_gateway_auth_core::Error::DatabaseUnavailable)
            }
        }
    }

    pub async fn cached_key_mapping(&self, claim: MappedClaim<'_>) -> Option<Value> {
        self.read::<String>(&mapping_object(claim))
            .await
            .map(Value::String)
    }

    pub async fn cache_key_mapping(&self, claim: MappedClaim<'_>, value: &Value, ttl: Duration) {
        if let Some(text) = value.as_str() {
            self.write(&mapping_object(claim), text.to_owned(), Some(ttl))
                .await;
        }
    }

    pub async fn key_mapping_hash(
        &self,
        claim_field: &str,
        claim_value: &str,
        issuer: Option<&str>,
    ) -> Result<Option<KeyHash>, litellm_db::Error> {
        self.mappings
            .find_mapped_token(claim_field, claim_value, issuer)
            .await
            .map(|token| token.map(KeyHash::new))
    }
}

/// What a sign-in finds before anything is written.
#[derive(Debug, PartialEq)]
pub enum Found {
    /// A user the sign-in writes nothing to.
    Settled(UserEntry),
    /// A user the sign-in links its SSO id to or gives its email.
    Owing(UserEntry),
    /// No user, which the sign-in creates under `user_id_upsert`.
    Absent,
}

/// Whether resolving `sign_in` links its SSO id to `user`, the user it found: one found by its
/// own id that has no SSO id, or one found by its email. Under `links_any_user` only an email
/// match is linked.
fn owes_link(user: &UserEntry, sign_in: &SignIn) -> bool {
    let Some(sso_user_id) = &sign_in.sso_user_id else {
        return false;
    };
    match (user.user_id == sign_in.user_id, sign_in.links_any_user) {
        (true, true) => false,
        (true, false) => user.sso_user_id.is_none() && *sso_user_id == user.user_id,
        (false, _) => user.sso_user_id.as_ref() != Some(sso_user_id),
    }
}

/// The user and email one backfill attempt is remembered under, as Python's `in_use_key`.
fn backfill_key(user: &UserEntry, email: &str) -> (String, String) {
    (user.user_id.clone(), email.to_lowercase())
}

/// `time.time()`, which `cache_team_object` stamps a team with.
fn now() -> f64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// The ids a bounded registry caches whole, `None` for its overflow word.
trait Registry: FromValue + IntoValue {
    fn from_ids(ids: Option<Vec<String>>) -> Self;
    fn into_ids(self) -> Option<Vec<String>>;
}

impl Registry for RestrictedEndUsers {
    fn from_ids(ids: Option<Vec<String>>) -> Self {
        ids.map_or(Self::Overflow, Self::Ids)
    }

    fn into_ids(self) -> Option<Vec<String>> {
        match self {
            Self::Ids(ids) => Some(ids),
            Self::Overflow => None,
        }
    }
}

impl Registry for TagNames {
    fn from_ids(names: Option<Vec<String>>) -> Self {
        names.map_or(Self::Overflow, Self::Names)
    }

    fn into_ids(self) -> Option<Vec<String>> {
        match self {
            Self::Names(names) => Some(names),
            Self::Overflow => None,
        }
    }
}

/// `_tag_component`: `value` as an AI tool tag spells it.
fn tag_component(value: &str) -> String {
    value.replace('%', "%25").replace(':', "%3A")
}

fn object(hash: &KeyHash) -> AuthObject {
    AuthObject::Key(hash.as_str().to_owned())
}

fn mapping_object(claim: MappedClaim<'_>) -> AuthObject {
    AuthObject::JwtKeyMapping {
        issuer: claim.issuer.map(str::to_owned),
        claim_name: claim.field.to_owned(),
        claim_value: claim.value.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::host::auth::keys::{self, Held};

    fn store(held: &Held) -> AuthStore {
        AuthStore::new(keys::memory_cache(), held.database())
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_team_found_by_its_alias_is_cached_under_the_alias_and_its_id() {
        let held = Held::start().await;
        held.insert_named(
            "LiteLLM_TeamTable",
            &json!({"team_id": "team-1", "team_alias": "alpha"}),
        )
        .await;
        let store = store(&held);
        let id_of = |read: Result<AliasMatch<TeamEntry>, Error>| match read {
            Ok(AliasMatch::Found(team)) => Some(team.team_id),
            _ => None,
        };

        let from_database = id_of(store.find_team_by_alias("alpha").await);
        held.execute(r#"DELETE FROM "LiteLLM_TeamTable""#).await;
        let by_alias = id_of(store.find_team_by_alias("alpha").await);
        let by_id = store.find_team("team-1").await.unwrap();

        assert_eq!(
            (from_database, by_alias, by_id.map(|team| team.team_alias)),
            (
                Some("team-1".to_owned()),
                Some("team-1".to_owned()),
                Some(Some("alpha".to_owned()))
            )
        );
    }

    const JOINED: &str =
        r#"INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id) VALUES ('user-1', 'team-1')"#;
    const LEFT: &str = r#"DELETE FROM "LiteLLM_TeamMembership""#;

    #[rstest]
    #[case::a_member(JOINED, LEFT, true)]
    #[case::no_member(LEFT, JOINED, false)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_membership_is_cached_whether_or_not_the_user_is_a_member(
        #[case] before: &'static str,
        #[case] after: &'static str,
        #[case] member: bool,
    ) {
        let held = Held::start().await;
        held.execute(before).await;
        let store = store(&held);
        let read = async || {
            let membership = store.find_team_membership("user-1", "team-1").await;
            membership.unwrap().is_some()
        };

        let from_database = read().await;
        held.execute(after).await;
        let cached = read().await;

        assert_eq!((from_database, cached), (member, member));
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_user_read_from_the_database_is_cached() {
        let held = Held::start().await;
        held.insert_named("LiteLLM_UserTable", &json!({"user_id": "user-1"}))
            .await;
        let store = store(&held);
        let read = async || match store
            .find_sign_in_user(&SignIn::by_id("user-1"))
            .await
            .unwrap()
        {
            Found::Settled(user) => Some(user.user_id),
            Found::Owing(_) | Found::Absent => None,
        };

        let from_database = read().await;
        held.execute(r#"DELETE FROM "LiteLLM_UserTable""#).await;
        let cached = read().await;

        assert_eq!(
            (from_database, cached),
            (Some("user-1".to_owned()), Some("user-1".to_owned()))
        );
    }

    const ROWS: &str = r#"INSERT INTO "LiteLLM_EndUserTable" (user_id, spend, blocked) VALUES
        ('eu-spent', 3, false), ('eu-spent-too', 4, false), ('eu-blocked', 0, true)"#;
    const A_LATER_BLOCK: &str = r#"INSERT INTO "LiteLLM_EndUserTable" (user_id, spend, blocked)
        VALUES ('eu-blocked-later', 0, true)"#;
    const AS_MANY_BLOCKED_AS_THE_CACHE_HOLDS: &str = r#"INSERT INTO "LiteLLM_EndUserTable"
        (user_id, spend, blocked) SELECT 'eu-many-' || n, 0, true FROM generate_series(1, 4999) n"#;
    const ONE_MORE_BLOCKED: &str = r#"INSERT INTO "LiteLLM_EndUserTable" (user_id, spend, blocked)
        VALUES ('eu-one-more', 0, true)"#;
    const NO_BLOCKED: &str = r#"DELETE FROM "LiteLLM_EndUserTable" WHERE blocked"#;
    const NO_ROWS: &str = r#"DELETE FROM "LiteLLM_EndUserTable""#;

    async fn stored() -> (AuthStore, Held) {
        let held = Held::start().await;
        held.execute(ROWS).await;
        let store = AuthStore::new(keys::memory_cache(), held.database())
            .with_lookup_deadline(Duration::from_millis(500));
        (store, held)
    }

    /// The spend of the row `store` reads for `end_user_id`, `None` when it reads no row, and
    /// an error when the database did not give it.
    async fn spend(store: &AuthStore, end_user_id: &str) -> Result<Option<f64>, ()> {
        match store.find_end_user(end_user_id).await {
            EndUserRead::Row(end_user) => Ok(Some(end_user.spend)),
            EndUserRead::NoRow => Ok(None),
            EndUserRead::Unread(_) => Err(()),
        }
    }

    #[rstest]
    #[case::a_row_that_restricts_something("eu-blocked", Ok(Some(0.0)))]
    #[case::a_row_that_only_describes_the_end_user("eu-spent", Ok(None))]
    #[case::no_row("eu-new", Ok(None))]
    #[tokio::test(flavor = "multi_thread")]
    async fn only_an_end_user_among_the_restricted_ids_has_its_row_read(
        #[case] end_user_id: &str,
        #[case] read: Result<Option<f64>, ()>,
    ) {
        let (store, _held) = stored().await;

        assert_eq!(spend(&store, end_user_id).await, read);
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_row_and_the_restricted_ids_are_cached_once_read() {
        let (store, held) = stored().await;

        let from_database = spend(&store, "eu-blocked").await;
        held.execute(NO_ROWS).await;
        held.execute(A_LATER_BLOCK).await;

        assert_eq!(
            (
                from_database,
                spend(&store, "eu-blocked").await,
                spend(&store, "eu-blocked-later").await
            ),
            (Ok(Some(0.0)), Ok(Some(0.0)), Ok(None))
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn as_many_restricted_ids_as_the_cache_holds_still_spare_the_others_a_read() {
        let (store, held) = stored().await;
        held.execute(AS_MANY_BLOCKED_AS_THE_CACHE_HOLDS).await;

        assert_eq!(spend(&store, "eu-spent").await, Ok(None));
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn more_restricted_ids_than_the_cache_holds_read_every_end_user_by_its_id() {
        let (store, held) = stored().await;
        held.execute(AS_MANY_BLOCKED_AS_THE_CACHE_HOLDS).await;
        held.execute(ONE_MORE_BLOCKED).await;

        let by_id = spend(&store, "eu-spent").await;
        held.execute(NO_BLOCKED).await;

        assert_eq!(
            (
                by_id,
                spend(&store, "eu-spent-too").await,
                spend(&store, "eu-new").await
            ),
            (Ok(Some(3.0)), Ok(Some(4.0)), Ok(None))
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_database_that_stalls_fails_the_read_at_the_deadline_and_holds_no_later_one() {
        let (store, held) = stored().await;
        let stalled = held.locking("LiteLLM_EndUserTable").await;

        let while_stalled = spend(&store, "eu-blocked").await;
        stalled.rollback().await.unwrap();

        assert_eq!(
            (
                while_stalled,
                spend(&store, "eu-blocked").await,
                spend(&store, "eu-spent").await
            ),
            (Err(()), Ok(Some(0.0)), Ok(Some(3.0)))
        );
    }

    const AS_MANY_TAGS_AS_THE_CACHE_HOLDS: &str = r#"
        INSERT INTO "LiteLLM_TagTable" (tag_name) SELECT 'tag-' || n FROM generate_series(1, 5000) n;
    "#;
    const ONE_MORE_TAG: &str = r#"INSERT INTO "LiteLLM_TagTable" (tag_name) VALUES ('tag-0')"#;

    /// Tags the gateway could not all list may name the caller's team, so it is taken as budgeted.
    #[rstest]
    #[case::as_many_as_the_cache_holds(&[AS_MANY_TAGS_AS_THE_CACHE_HOLDS], false)]
    #[case::more_than_the_cache_holds(&[AS_MANY_TAGS_AS_THE_CACHE_HOLDS, ONE_MORE_TAG], true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_team_is_taken_as_budgeted_only_when_its_tags_cannot_all_be_listed(
        #[case] tags: &[&'static str],
        #[case] budgeted: bool,
    ) {
        let (store, held) = stored().await;
        for insert in tags {
            held.execute(insert).await;
        }

        assert_eq!(store.has_ai_tool_tag("team", Some("user")).await, budgeted);
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_team_is_taken_as_budgeted_while_the_database_does_not_list_the_tags() {
        let (store, held) = stored().await;
        let stalled = held.locking("LiteLLM_TagTable").await;

        let while_stalled = store.has_ai_tool_tag("team", None).await;
        stalled.rollback().await.unwrap();

        assert!(while_stalled);
    }
}

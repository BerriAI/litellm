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
    AliasMatch, BudgetDatabase, CustomerHierarchyDatabase, EndUserDatabase, Error, KeyDatabase,
    ObjectPermissions, OrganizationDatabase, ProjectDatabase, TeamDatabase, TeamMembershipDatabase,
    UserDatabase, SignedIn,
};
use litellm_gateway_auth_core::{
    Caller, KeyHash,
    customer::{CustomerHierarchy, CustomerIdentity, CustomerReadError},
};
use litellm_gateway_auth_core::authn::jwt::MappedClaim;
use litellm_redis_store::{
    FromValue, IntoValue,
    auth_cache::{
        AuthCache, AuthObject, BudgetEntry, CustomerHierarchyEntry, EndUserEntry, KeyEntry,
        ObjectPermissionEntry, OrganizationEntry, ProjectEntry, RestrictedEndUsers, Settings,
        TeamEntry, TeamMembershipEntry, TeamMembershipReservation, UserEntry,
    },
};
use litellm_repositories::{
    BudgetRepository, CustomerHierarchyRepository, Database, EndUserRepository, Inserted,
    JwtKeyMappingRepository, KeyRepository, NewUserDefaults, ObjectPermissionRepository,
    OrganizationRepository, ProjectRepository, Side, SignIn, TeamMembershipRepository,
    TeamRepository, UserRepository,
};
use serde_json::Value;
use tokio::sync::Mutex;

use super::{NativeRows, customer};

const ORG_CACHE_TTL: Duration = Duration::from_secs(5);

/// How long Python waits before it asks again whether a user may take an email, its
/// `db_cache_expiry`.
const EMAIL_BACKFILL_TTL: Duration = Duration::from_secs(5);

/// How many of those answers Python remembers, the size of its `email_in_use_checked_at`.
const EMAIL_BACKFILLS_KEPT: u64 = 1000;

/// `END_USER_RESTRICTED_REGISTRY_MAX_SIZE`.
const RESTRICTED_IDS_MAX: usize = 5000;
/// `REGISTRY_ERROR_NEGATIVE_CACHE_TTL`.
const RESTRICTED_IDS_ERROR_TTL: Duration = Duration::from_secs(30);
/// How long `bounded_db_lookup` gives an auth read, the default of
/// `PROXY_DB_LOOKUP_DEADLINE_SECONDS`, a variable the gateway does not read yet.
const LOOKUP_DEADLINE: Duration = Duration::from_secs(10);

pub struct AuthStore {
    cache: Arc<AuthCache>,
    keys: KeyDatabase,
    teams: TeamDatabase,
    organizations: OrganizationDatabase,
    budgets: BudgetDatabase,
    projects: ProjectDatabase,
    memberships: TeamMembershipDatabase,
    users: UserDatabase,
    mappings: JwtKeyMappingRepository,
    /// The users and emails a backfill was tried for within [`EMAIL_BACKFILL_TTL`].
    email_backfills_tried: moka::future::Cache<(String, String), ()>,
    end_users: EndUserDatabase,
    customers: CustomerHierarchyDatabase,
    object_permissions: ObjectPermissions,
    /// Lets one request at a time load the restricted end-user ids (`_END_USER_REGISTRY_LOAD_LOCK`).
    restricted_ids_loading: Mutex<()>,
    lookup_deadline: Duration,
}

/// What the store read of an end user.
pub enum EndUserRead {
    Row(Box<EndUserEntry>),
    /// No row, or a row that restricts nothing.
    NoRow,
    /// The database did not give the row.
    Unread,
}

impl AuthStore {
    /// The store over `database`, with a repository for each object it reads.
    pub fn new(cache: Arc<AuthCache>, database: Database) -> Self {
        let object_permissions = Arc::new(ObjectPermissionRepository::new(database.clone()));
        Self {
            cache,
            customers: CustomerHierarchyDatabase::new(CustomerHierarchyRepository::new(
                database.clone(),
            )),
            keys: KeyDatabase::new(
                Arc::new(KeyRepository::new(database.clone())),
                object_permissions.clone(),
            ),
            teams: TeamDatabase::new(
                Arc::new(TeamRepository::new(database.clone())),
                object_permissions.clone(),
            ),
            projects: ProjectDatabase::new(Arc::new(ProjectRepository::new(database.clone()))),
            organizations: OrganizationDatabase::new(Arc::new(OrganizationRepository::new(
                database.clone(),
            ))),
            budgets: BudgetDatabase::new(Arc::new(BudgetRepository::new(database.clone()))),
            memberships: TeamMembershipDatabase::new(Arc::new(TeamMembershipRepository::new(
                database.clone(),
            ))),
            users: UserDatabase::new(Arc::new(UserRepository::new(database.clone()))),
            mappings: JwtKeyMappingRepository::new(database.clone()),
            email_backfills_tried: moka::future::Cache::builder()
                .max_capacity(EMAIL_BACKFILLS_KEPT)
                .time_to_live(EMAIL_BACKFILL_TTL)
                .build(),
            end_users: EndUserDatabase::new(Arc::new(EndUserRepository::new(database))),
            object_permissions: ObjectPermissions::new(object_permissions),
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

    pub(super) async fn fill_object_permission(
        &self,
        id: Option<&str>,
        permission: &mut Option<ObjectPermissionEntry>,
    ) -> Result<(), Error> {
        let Some(id) = id.filter(|id| !id.is_empty() && permission.is_none()) else {
            return Ok(());
        };
        *permission = self.object_permission(id).await?;
        Ok(())
    }

    pub(super) async fn object_permission(
        &self,
        id: &str,
    ) -> Result<Option<ObjectPermissionEntry>, Error> {
        let object = AuthObject::ObjectPermission(id.to_owned());
        if let Some(cached) = self.read(&object).await {
            return Ok(Some(cached));
        }
        let read = self.object_permissions.read(id, Side::Read);
        let found =
            litellm_db::within(Some(self.lookup_deadline), async { Ok(read.await) }).await??;
        if let Some(row) = &found {
            self.write(&object, row.clone(), None).await;
        }
        Ok(found)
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

    /// `get_team_member_default_budget`: the budget row a team names as its members' default, from
    /// the cache or the database under the store's lookup deadline, cached only when found.
    pub async fn team_member_default_budget(
        &self,
        budget_id: &str,
    ) -> Result<Option<BudgetEntry>, Error> {
        let object = AuthObject::TeamMemberDefaultBudget(budget_id.to_owned());
        if let Some(budget) = self.read(&object).await {
            return Ok(Some(budget));
        }
        let read = self.budgets.team_member_default(budget_id);
        let budget =
            litellm_db::within(Some(self.lookup_deadline), async { Ok(read.await) }).await??;
        if let Some(budget) = &budget {
            self.write(&object, budget.clone(), None).await;
        }
        Ok(budget)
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

    /// Reads the customer scopes named by the request without registering customers or serving
    /// their policies. Missing or unreadable requested scopes leave that request to Python.
    pub async fn customer_hierarchy(
        &self,
        identity: &CustomerIdentity,
    ) -> Result<Option<Box<CustomerHierarchy>>, CustomerReadError> {
        let at = jiff::Timestamp::now();
        let org = if let Some(alias) = &identity.organization_alias {
            let object = AuthObject::CustomerOrgAlias(alias.clone());
            let entry: CustomerHierarchyEntry = match self.read(&object).await {
                Some(entry) => entry,
                None => {
                    let lease = self.cache.lease(&object).await;
                    let row = self
                        .bounded(
                            "customer_org_alias",
                            self.customers.organization_alias(alias, at),
                        )
                        .await;
                    match row.ok_or(CustomerReadError::Unread)? {
                        AliasMatch::Absent => return Err(CustomerReadError::OrganizationMissing),
                        AliasMatch::Ambiguous => {
                            return Err(CustomerReadError::OrganizationAmbiguous);
                        }
                        AliasMatch::Found(entry) => {
                            self.cache_customer(&object, lease.as_deref(), &entry, None)
                                .await;
                            entry
                        }
                    }
                }
            };
            let hierarchy = customer::project(entry)?;
            if hierarchy.member.is_some() || hierarchy.organization.alias.as_ref() != Some(alias) {
                return Err(CustomerReadError::Unread);
            }
            Some(hierarchy)
        } else {
            None
        };
        let member = if let Some(id) = &identity.member_id {
            let object = AuthObject::CustomerMember(id.clone());
            let entry: CustomerHierarchyEntry = match self.read(&object).await {
                Some(entry) => entry,
                None => {
                    let lease = self.cache.lease(&object).await;
                    let member = self
                        .bounded("customer_member", self.customers.member(id, at))
                        .await
                        .ok_or(CustomerReadError::Unread)?
                        .ok_or(CustomerReadError::MemberMissing)?;
                    let ttl = member.next_override_expiry.map(|expiry| {
                        Duration::from_micros(
                            expiry
                                .utc_microseconds()
                                .saturating_sub(at.as_microsecond())
                                .max(1_000_000) as u64,
                        )
                    });
                    self.cache_customer(&object, lease.as_deref(), &member.hierarchy, ttl)
                        .await;
                    member.hierarchy
                }
            };
            let hierarchy = customer::project(entry)?;
            if hierarchy
                .member
                .as_ref()
                .is_none_or(|member| &member.id != id)
            {
                return Err(CustomerReadError::Unread);
            }
            Some(hierarchy)
        } else {
            None
        };
        identity
            .select(org, member)
            .map(|selected| selected.map(Box::new))
    }

    pub async fn with_customer_hierarchy(
        &self,
        mut caller: Caller<NativeRows>,
        identity: &CustomerIdentity,
    ) -> Result<Caller<NativeRows>, CustomerReadError> {
        caller.customer_hierarchy = Box::pin(self.customer_hierarchy(identity)).await?;
        Ok(caller)
    }

    async fn cache_customer(
        &self,
        object: &AuthObject,
        lease: Option<&str>,
        entry: &CustomerHierarchyEntry,
        ttl: Option<Duration>,
    ) {
        let ttl = match (ttl, self.cache.settings().memory_ttl) {
            (Some(expiry), Some(default)) => Some(expiry.min(default).max(Duration::from_secs(1))),
            (expiry, _) => expiry,
        };
        let value = entry.clone().into_value();
        if self.cache.has_redis() {
            self.cache.set_leased(None, object, lease, value, ttl).await;
        } else if let Err(error) = self.cache.set_local(object, value, ttl) {
            tracing::warn!(error = %litellm_error::Report::new(&error), "a customer hierarchy was not cached");
        }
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
            Some(Some(end_user)) => {
                self.write(&object, end_user.clone(), None).await;
                EndUserRead::Row(Box::new(end_user))
            }
            Some(None) => EndUserRead::NoRow,
            None => EndUserRead::Unread,
        }
    }

    /// `_load_end_user_restricted_registry`: the ids of the end users whose row restricts
    /// something, cached whole and loaded by one request at a time. `None` when there are more
    /// than the cache holds or the database did not list them in time, which the cache remembers
    /// too, so every end user is read by its id until that expires.
    async fn restricted_ids(&self) -> Option<Vec<String>> {
        let object = AuthObject::EndUserRestrictedRegistry;
        let cached = async || self.read::<RestrictedEndUsers>(&object).await.map(usable);
        if let Some(ids) = cached().await {
            return ids;
        }
        let _loading = match self.restricted_ids_loading.try_lock() {
            Ok(loading) => loading,
            Err(_) => {
                let loading = self.restricted_ids_loading.lock().await;
                if let Some(ids) = cached().await {
                    return ids;
                }
                loading
            }
        };
        let limit = i64::try_from(RESTRICTED_IDS_MAX + 1).unwrap_or(i64::MAX);
        let listing = self.end_users.find_restricted_ids(limit);
        match self.bounded_db_lookup("end_user_registry", listing).await {
            Some(ids) if ids.len() > RESTRICTED_IDS_MAX => {
                self.write(&object, RestrictedEndUsers::Overflow, None)
                    .await;
                None
            }
            Some(ids) => {
                self.write(&object, RestrictedEndUsers::Ids(ids.clone()), None)
                    .await;
                Some(ids)
            }
            None => {
                let ttl = Some(RESTRICTED_IDS_ERROR_TTL);
                self.write(&object, RestrictedEndUsers::Overflow, ttl).await;
                None
            }
        }
    }

    /// `bounded_db_lookup`: `read`, or `None` when it fails or does not answer within the
    /// deadline, so a database that stalls holds no request, and no lock, longer than that.
    async fn bounded_db_lookup<T>(
        &self,
        lookup: &'static str,
        read: impl Future<Output = Result<T, Error>>,
    ) -> Option<T> {
        match tokio::time::timeout(self.lookup_deadline, read).await {
            Ok(Ok(read)) => Some(read),
            Ok(Err(error)) => {
                tracing::warn!(
                    error = %litellm_error::Report::new(&error),
                    lookup,
                    "an auth object was not read from the database"
                );
                None
            }
            Err(_) => {
                tracing::warn!(
                    lookup,
                    deadline = ?self.lookup_deadline,
                    "the database did not answer an auth read in time"
                );
                None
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

/// The cached ids, or `None` when they overflowed and every end user is read by its id.
fn usable(cached: RestrictedEndUsers) -> Option<Vec<String>> {
    match cached {
        RestrictedEndUsers::Ids(ids) => Some(ids),
        RestrictedEndUsers::Overflow => None,
    }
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
            EndUserRead::Unread => Err(()),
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

    fn store(held: &Held) -> AuthStore {
        AuthStore::new(keys::memory_cache(), held.database())
    }

    const CUSTOMER_ROWS: &str = r#"
        INSERT INTO "LiteLLM_BudgetTable"
            (budget_id, max_budget, rpm_limit, allowed_models, cap_policy, budget_limits, created_by, updated_by)
        VALUES ('customer-template', 30, 11, ARRAY['claude'], 'pause_until_reset',
                '[{"budget_duration":"1d","max_budget":20}]', 'test', 'test'),
               ('customer-override', NULL, 24, ARRAY[]::text[], 'pause_allow_increase',
                '[{"budget_duration":"1h","max_budget":10}]', 'test', 'test');
        INSERT INTO "LiteLLM_CustomerOrganizationTable" (customer_org_id, alias, budget_id, created_by, updated_by)
        VALUES ('customer-org', 'known', 'customer-template', 'test', 'test'),
               ('ambiguous-one', 'shared', NULL, 'test', 'test'),
               ('ambiguous-two', 'shared', NULL, 'test', 'test');
        INSERT INTO "LiteLLM_CustomerTeamTable"
            (customer_team_id, parent_org_id, alias, budget_id, budget_override_id, budget_override_expires_at, created_by, updated_by)
        VALUES ('team-first', 'customer-org', 'First', 'customer-template', 'customer-override', '2001-01-01', 'test', 'test'),
               ('team-second', 'customer-org', 'Second', 'customer-template', 'customer-override', '2099-01-01', 'test', 'test');
        INSERT INTO "LiteLLM_CustomerMemberTable"
            (customer_member_id, parent_org_id, parent_team_ids, spend, created_by, updated_by)
        VALUES ('customer-member', 'customer-org', ARRAY['team-first', 'team-second'], 17, 'test', 'test');
    "#;

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn customer_context_uses_parent_order_and_active_overrides_and_reuses_the_cache() {
        let held = Held::start().await;
        held.execute(CUSTOMER_ROWS).await;
        let store = store(&held);
        let identity = CustomerIdentity {
            organization_alias: Some("known".into()),
            member_id: Some("customer-member".into()),
            team_id: Some("team-second".into()),
        };

        let caller =
            Caller::master_key(litellm_gateway_auth_core::record::EndUserRecord::default());
        let caller = store
            .with_customer_hierarchy(caller, &identity)
            .await
            .unwrap();
        let hierarchy = caller.customer_hierarchy.unwrap();
        let team = hierarchy.team().unwrap();
        assert_eq!(hierarchy.organization.id, "customer-org");
        assert_eq!(hierarchy.member.as_ref().unwrap().spend, 17.0);
        assert_eq!(hierarchy.teams[0].id, "team-first");
        assert_eq!(hierarchy.teams[0].rpm_limit, Some(11));
        assert_eq!(team.id, "team-second");
        assert_eq!(team.rpm_limit, Some(24));
        assert_eq!(
            team.allowed_models.as_deref(),
            Some(["claude".to_owned()].as_slice())
        );
        let [window] = team.budget_limits.as_slice() else {
            panic!("expected the override window");
        };
        assert_eq!(window.budget_duration, "1h");

        held.execute(
            r#"
            DELETE FROM "LiteLLM_CustomerMemberTable";
            UPDATE "LiteLLM_CustomerOrganizationTable" SET spend = 100;
        "#,
        )
        .await;
        assert_eq!(
            store.customer_hierarchy(&identity).await.unwrap(),
            Some(hierarchy)
        );
        let org = store
            .customer_hierarchy(&CustomerIdentity {
                member_id: None,
                team_id: None,
                ..identity
            })
            .await
            .unwrap()
            .unwrap();
        assert_eq!(org.organization.spend, 0.0);
    }

    #[rstest]
    #[case::missing_org(Some("missing"), None, CustomerReadError::OrganizationMissing)]
    #[case::ambiguous_org(Some("shared"), None, CustomerReadError::OrganizationAmbiguous)]
    #[case::missing_member(Some("known"), Some("missing"), CustomerReadError::MemberMissing)]
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unresolved_requested_customer_does_not_become_an_unrestricted_context(
        #[case] org: Option<&str>,
        #[case] member: Option<&str>,
        #[case] error: CustomerReadError,
    ) {
        let held = Held::start().await;
        held.execute(CUSTOMER_ROWS).await;
        let store = store(&held);
        let identity = CustomerIdentity {
            organization_alias: org.map(str::to_owned),
            member_id: member.map(str::to_owned),
            team_id: None,
        };
        assert_eq!(store.customer_hierarchy(&identity).await, Err(error));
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

        let from_database = id_of(store.team_by_alias("alpha").await);
        held.execute(r#"DELETE FROM "LiteLLM_TeamTable""#).await;
        let by_alias = id_of(store.team_by_alias("alpha").await);
        let by_id = store.team("team-1").await.unwrap();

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
            let membership = store.team_membership("user-1", "team-1").await;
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
        let read = async || {
            let user = store.user("user-1").await.unwrap();
            user.map(|user| user.user_id)
        };

        let from_database = read().await;
        held.execute(r#"DELETE FROM "LiteLLM_UserTable""#).await;
        let cached = read().await;

        assert_eq!(
            (from_database, cached),
            (Some("user-1".to_owned()), Some("user-1".to_owned()))
        );
    }
}

//! The user repository: resolves a sign-in to its `LiteLLM_UserTable` row by id, then by SSO id, then by email,
//! linking the SSO id the way the Python `get_user_object` did, and backfills a missing email.

use jiff::Timestamp;
use litellm_db::Call;
use serde_json::Value;

use super::queries::{self, LensPrivacy, User};
use crate::database::DefaultSchema;
use crate::{Database, Inserted, Side, database::Connections};

const GET_USER_OBJECT: Call = Call {
    call_type: "get_user_object",
    table: None,
    operation: None,
};

const FIND_FIRST_USER: Call = Call {
    call_type: "find_first",
    table: Some("LiteLLM_UserTable"),
    operation: Some("select"),
};

const UPDATE_MANY_USERS: Call = Call {
    call_type: "update_many",
    table: Some("LiteLLM_UserTable"),
    operation: Some("update"),
};

const UPDATE_USER: Call = Call {
    call_type: "update",
    table: Some("LiteLLM_UserTable"),
    operation: Some("update"),
};

const CREATE_USER: Call = Call {
    call_type: "create",
    table: Some("LiteLLM_UserTable"),
    operation: Some("insert"),
};

const USER_RAW: Call = Call {
    call_type: "query_raw",
    table: Some("LiteLLM_UserTable"),
    operation: Some("query_raw"),
};

/// Who is signing in: the requested id plus the sign-in's SSO id and email. `links_any_user` is
/// `LITELLM_EMAIL_FALLBACK_LINKS_ANY_USER`, which lets an email match any row and skips the SSO link guards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignIn {
    pub user_id: String,
    pub sso_user_id: Option<String>,
    pub user_email: Option<String>,
    pub email_verified: Option<bool>,
    pub links_any_user: bool,
}

impl SignIn {
    /// A sign-in that carries only `user_id`, as a plain lookup by id makes it.
    pub fn by_id(user_id: &str) -> Self {
        Self {
            user_id: user_id.to_owned(),
            sso_user_id: None,
            user_email: None,
            email_verified: None,
            links_any_user: false,
        }
    }
}

/// What `default_internal_user_params` sets on a user created at sign-in. The host resolves them, the reset time
/// of `budget_duration` and the opening windows of `budget_limits` included. `None` leaves the column unset.
#[derive(Clone, Debug, Default)]
pub struct NewUserDefaults {
    pub user_role: Option<String>,
    pub max_budget: Option<f64>,
    pub budget_duration: Option<String>,
    pub budget_reset_at: Option<Timestamp>,
    pub models: Option<Vec<String>>,
    pub budget_limits: Option<Value>,
    pub tpm_limit: Option<i64>,
    pub rpm_limit: Option<i64>,
    pub max_parallel_requests: Option<i32>,
    pub user_alias: Option<String>,
    pub team_id: Option<String>,
    pub organization_id: Option<String>,
    pub object_permission_id: Option<String>,
    pub password_reset_required: Option<bool>,
    pub metadata: Option<Value>,
    pub allowed_cache_controls: Option<Vec<String>>,
    pub policies: Option<Vec<String>>,
    pub model_max_budget: Option<Value>,
}

/// Whether resolving a sign-in stored its SSO id on the user it found. `Linked` is written by the time the
/// resolve returns, `Pending` is written in the background after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SsoLink {
    Unchanged,
    Linked,
    Pending,
}

/// The user a sign-in resolved to, as read before any link, except that an email match linked in line carries
/// its new SSO id, and how its SSO id was linked.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolution {
    pub user: User,
    pub sso_link: SsoLink,
}

/// Reads, links and provisions `LiteLLM_UserTable` rows.
pub struct UserRepository {
    database: Database,
}

impl UserRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The user `sign_in` resolves to, with its organization memberships, or `None` when no row matches.
    /// `side` is where the id and SSO id lookup reads, the writer for callers that must see their own writes.
    pub async fn resolve(
        &self,
        sign_in: &SignIn,
        side: Side,
    ) -> Result<Option<User>, litellm_db::Error> {
        let resolved = self
            .database
            .run(GET_USER_OBJECT, || async {
                resolve_once(&mut &self.database, sign_in, side).await
            })
            .await?;
        if let Some((user_id, sso_user_id)) = resolved.link_later {
            self.set_sso_user_id_later(user_id, sso_user_id);
        }
        Ok(resolved.user)
    }

    /// [`Self::resolve`], with whether it linked the sign-in's SSO id to the user it found. A link under
    /// `links_any_user` is `Pending`, made in the background after this returns.
    pub async fn resolve_sign_in(
        &self,
        sign_in: &SignIn,
        side: Side,
    ) -> Result<Option<Resolution>, litellm_db::Error> {
        let resolved = self
            .database
            .run(GET_USER_OBJECT, || async {
                resolve_once(&mut &self.database, sign_in, side).await
            })
            .await?;
        let sso_link = match (&resolved.link_later, resolved.linked) {
            (Some(_), _) => SsoLink::Pending,
            (None, true) => SsoLink::Linked,
            (None, false) => SsoLink::Unchanged,
        };
        if let Some((user_id, sso_user_id)) = resolved.link_later {
            self.set_sso_user_id_later(user_id, sso_user_id);
        }
        Ok(resolved.user.map(|user| Resolution { user, sso_link }))
    }

    /// The user `sign_in` resolves to, read without linking its SSO id: the id or SSO id match, else the email
    /// match [`Self::resolve`] would link. For a caller that decides on the user before it lets anything be written.
    pub async fn find(
        &self,
        sign_in: &SignIn,
        side: Side,
    ) -> Result<Option<User>, litellm_db::Error> {
        self.database
            .run(GET_USER_OBJECT, || async {
                find_once(&mut &self.database, sign_in, side).await
            })
            .await
    }

    /// Whether a user other than `user_id` holds `user_email`, ignoring case.
    pub async fn email_belongs_to_another_user(
        &self,
        user_email: &str,
        user_id: &str,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(FIND_FIRST_USER, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::email_belongs_to_another_user(db, user_email, user_id).await
                    })
            })
            .await
    }

    /// Sets `user_email` on a user with none, unless another user holds it and `links_any_user` is off. Returns
    /// the email now stored, or `None` when another user holds it or the row is gone.
    pub async fn backfill_email(
        &self,
        user_id: &str,
        user_email: &str,
        links_any_user: bool,
    ) -> Result<Option<String>, litellm_db::Error> {
        self.database
            .run(UPDATE_MANY_USERS, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::backfill_user_email(db, user_id, user_email, links_any_user).await
                    })
            })
            .await
    }

    /// [`Self::backfill_email`], returning the row as stored rather than its email, or `None` when another user
    /// holds the email or the row is gone.
    pub async fn backfill_email_returning(
        &self,
        user_id: &str,
        user_email: &str,
        links_any_user: bool,
    ) -> Result<Option<User>, litellm_db::Error> {
        self.database
            .run(UPDATE_MANY_USERS, || async {
                backfill_once(&mut &self.database, user_id, user_email, links_any_user).await
            })
            .await
    }

    /// Sets the role of `user_id` and returns the row as stored, or `None` when no row has that id.
    pub async fn set_role(
        &self,
        user_id: &str,
        user_role: &str,
    ) -> Result<Option<User>, litellm_db::Error> {
        self.database
            .run(UPDATE_USER, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::set_user_role(db, user_id, user_role).await
                    })
            })
            .await
    }

    /// Deactivates the user without overwriting concurrent metadata edits.
    pub async fn deactivate(
        &self,
        user_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        self.database
            .run(USER_RAW, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::deactivate(db, user_id).await
                    })
            })
            .await
    }

    /// The Lens privacy settings of `user_id` from the writer, or `None` when no row has that id.
    pub async fn lens_privacy(
        &self,
        user_id: &str,
    ) -> Result<Option<LensPrivacy>, litellm_db::Error> {
        self.database
            .run(USER_RAW, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::find_lens_privacy(db, user_id).await
                    })
            })
            .await
    }

    /// Sets the Lens privacy settings that are given and keeps the others; both as stored, or `None` when no row has
    /// that id.
    pub async fn set_lens_privacy(
        &self,
        user_id: &str,
        opted_out: Option<bool>,
        excluded: Option<bool>,
    ) -> Result<Option<LensPrivacy>, litellm_db::Error> {
        self.database
            .run(USER_RAW, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::set_lens_privacy(db, user_id, opted_out, excluded).await
                    })
            })
            .await
    }

    /// The first `limit` users an admin excluded from Lens whose id comes after `cursor`, in id order, from the
    /// writer.
    pub async fn lens_exclusions(
        &self,
        cursor: Option<&str>,
        limit: i64,
    ) -> Result<Vec<String>, litellm_db::Error> {
        self.database
            .run(USER_RAW, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::find_lens_exclusions(db, cursor, limit).await
                    })
            })
            .await
    }

    /// Those of `user_ids` who opted out of Lens or were excluded from it, from the writer.
    pub async fn blocked_lens_owners(
        &self,
        user_ids: &[String],
    ) -> Result<Vec<String>, litellm_db::Error> {
        self.database
            .run(USER_RAW, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::find_blocked_lens_owners(db, user_ids).await
                    })
            })
            .await
    }

    /// Creates the user `sign_in` names with `defaults`, as `get_user_object` did under `user_id_upsert`. The
    /// email is stored unless another user holds it and `links_any_user` is off, and the SSO id only while
    /// `links_any_user` is off. A sign-in that loses to a concurrent one gets the row that won.
    pub async fn insert(
        &self,
        sign_in: &SignIn,
        defaults: &NewUserDefaults,
    ) -> Result<Inserted<User>, litellm_db::Error> {
        self.database
            .run(CREATE_USER, || async {
                insert_once(&mut &self.database, sign_in, defaults).await
            })
            .await
    }

    /// Records `sso_user_id` on `user_id` in the background, as Python did for an email match under
    /// `links_any_user`; the sign-in does not wait for it.
    fn set_sso_user_id_later(&self, user_id: String, sso_user_id: String) {
        let database = self.database.clone();
        litellm_call_scope::spawn_in_call(async move {
            let outcome = database
                .run(UPDATE_USER, || {
                    database.query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::set_sso_user_id(db, &user_id, &sso_user_id).await
                    })
                })
                .await;
            if let Err(error) = outcome {
                tracing::warn!(
                    error = %litellm_error::Report::new(&error),
                    "linking an SSO id to a user matched by email failed"
                );
            }
        });
    }

    pub async fn record_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn record_by_user_id_with_organization_memberships(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_with_organization_memberships(db, user_id).await
                    })
            })
            .await
    }

    pub async fn count_records(&self, side: crate::Side) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_UserTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc_take_skip(
        &self,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc_take_skip(db, take, skip).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_in(
        &self,
        user_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_in(db, user_id_in).await
                    })
            })
            .await
    }

    pub async fn record_by_user_id_with_object_permission(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id_with_object_permission(db, user_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_user_email(
        &self,
        user_email: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_user_email(db, user_email).await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc(db).await
                    })
            })
            .await
    }

    pub async fn records_by_password_set(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_password_set(db).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_in_and_user_email(
        &self,
        user_id_in: &[String],
        user_email: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_in_and_user_email(db, user_id_in, user_email)
                            .await
                    })
            })
            .await
    }

    pub async fn update_password_by_user_id(
        &self,
        user_id: &str,
        password: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_password_by_user_id(db, user_id, password).await,
                )
            })
            .await
    }

    pub async fn update_rows_metadata_by_user_id(
        &self,
        user_id: &str,
        metadata: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_metadata_by_user_id(db, user_id, metadata).await
                    },
                )
            })
            .await
    }

    pub async fn update_user_role_by_user_id(
        &self,
        user_id: &str,
        user_role: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_user_role_by_user_id(db, user_id, user_role).await,
                )
            })
            .await
    }

    pub async fn update_rows_budget_reset_at_and_spend_by_user_id(
        &self,
        user_id: &str,
        budget_reset_at: Option<chrono::DateTime<chrono::Utc>>,
        spend: f64,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_budget_reset_at_and_spend_by_user_id(
                            db,
                            user_id,
                            budget_reset_at,
                            spend,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn chat_user(&self, user_id: &str) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::chat_user(db, user_id).await,
                )
            })
            .await
    }

    pub async fn gateway_user_page(
        &self,
        cursor: Option<&str>,
        page_size: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::gateway_user_page(db, cursor, page_size).await,
                )
            })
            .await
    }
    pub async fn scim_users(
        &self,
        field: Option<&str>,
        value: Option<&str>,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::scim_users(db, field, value, take, skip).await
                    })
            })
            .await
    }

    pub async fn count_scim_users(
        &self,
        field: Option<&str>,
        value: Option<&str>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_UserTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_scim_users(db, field, value).await
                    })
            })
            .await
    }
    pub async fn insert_inviter(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_UserTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_inviter(db, values).await,
                )
            })
            .await
    }
    pub async fn lock_user_allowlists(
        &self,
        model_name: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_user_allowlists(db, model_name).await,
                )
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        user_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, user_id, cost).await,
                )
            })
            .await
    }
    pub async fn records_by_email_insensitive(
        &self,
        email: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_email_insensitive(db, email).await
                    })
            })
            .await
    }
    pub async fn window_limits_page(
        &self,
        cursor: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::window_limits_page(db, cursor, take).await,
                )
            })
            .await
    }

    pub async fn current_window_limits(
        &self,
        row_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::current_window_limits(db, row_id).await,
                )
            })
            .await
    }

    pub async fn compare_window_limits(
        &self,
        row_id: &str,
        expected_json: &str,
        updated_json: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::compare_window_limits(db, row_id, expected_json, updated_json)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn reset_spend_page(
        &self,
        rows: &serde_json::value::RawValue,
        guarded: bool,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        let (call, schema) = if guarded {
            (
                litellm_db::Call {
                    call_type: "execute_raw",
                    table: None,
                    operation: None,
                },
                crate::database::DefaultSchema::SearchPath,
            )
        } else {
            (CALL, crate::database::DefaultSchema::Public)
        };
        self.database
            .run(call, || {
                self.database
                    .query(crate::Side::Writer, schema, async |db| {
                        queries::reset_spend_page(db, rows).await
                    })
            })
            .await
    }
    pub async fn lock_artifact_owner(
        &self,
        user_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_artifact_owner(db, user_id).await,
                )
            })
            .await
    }

    pub async fn invitable_users(
        &self,
        user_ids: &[String],
        within_own_orgs: Option<&str>,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::invitable_users(db, user_ids, within_own_orgs).await,
                )
            })
            .await
    }

    pub async fn match_invitee(
        &self,
        search: &str,
        within_own_orgs: Option<&str>,
        exclude_user: &str,
        take: i32,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::match_invitee(db, search, within_own_orgs, exclude_user, take)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn suggest_invitees(
        &self,
        search: &str,
        within_own_orgs: Option<&str>,
        exclude_user: &str,
        take: i32,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::suggest_invitees(db, search, within_own_orgs, exclude_user, take)
                            .await
                    },
                )
            })
            .await
    }
    pub async fn member_addresses(
        &self,
        user_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::member_addresses(db, user_ids).await,
                )
            })
            .await
    }
    pub async fn set_onboarding_password(
        &self,
        user_id: &str,
        hashed: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_onboarding_password(db, user_id, hashed).await,
                )
            })
            .await
    }
    pub async fn billable_users(&self, side: crate::Side) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_UserTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::billable_users(db).await
                    })
            })
            .await
    }

    pub async fn records_by_emails(
        &self,
        emails: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_emails(db, emails).await
                    })
            })
            .await
    }

    pub async fn record_by_sso_user_id(
        &self,
        sso_user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_sso_user_id(db, sso_user_id).await
                    })
            })
            .await
    }

    pub async fn shadowing_placeholders(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::shadowing_placeholders(db).await,
                )
            })
            .await
    }

    pub async fn create_user_record(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_UserTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_user_record(db, values).await,
                )
            })
            .await
    }

    pub async fn insert_user_if_new(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_UserTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_user_if_new(db, values).await,
                )
            })
            .await
    }

    pub async fn lock_free_sso_seats(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_free_sso_seats(db).await,
                )
            })
            .await
    }
    pub async fn record_by_sso_user_id_with_organization_memberships(
        &self,
        sso_user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_sso_user_id_with_organization_memberships(
                            db,
                            sso_user_id,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn matching_users(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_users(db, criteria).await
                    })
            })
            .await
    }

    pub async fn records_by_user_email(
        &self,
        user_email: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_email(db, user_email).await
                    })
            })
            .await
    }

    pub async fn due_for_reset(
        &self,
        reset_at: chrono::DateTime<chrono::Utc>,
        take: Option<i32>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::due_for_reset(db, reset_at, take).await
                    })
            })
            .await
    }

    pub async fn users_and_key_aliases(
        &self,
        take: Option<i64>,
        skip: Option<i64>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::users_and_key_aliases(db, take, skip).await,
                )
            })
            .await
    }

    pub async fn first_matching_record(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_matching_record(db, criteria).await
                    })
            })
            .await
    }

    pub async fn upsert_user(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
        operations: &std::collections::BTreeMap<String, String>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_UserTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_user(db, insert_values, changes, operations).await,
                )
            })
            .await
    }
    pub async fn login_by_email(
        &self,
        email: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::login_by_email(db, email).await
                    })
            })
            .await
    }

    pub async fn note_breach_check(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::note_breach_check(db, user_id, changes).await,
                )
            })
            .await
    }

    pub async fn replace_password(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::replace_password(db, user_id, changes).await,
                )
            })
            .await
    }

    pub async fn refresh_sso_profile(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::refresh_sso_profile(db, user_id, changes).await,
                )
            })
            .await
    }

    pub async fn refresh_if_subject_matches(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
        subject: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::refresh_if_subject_matches(db, user_id, changes, subject).await
                    },
                )
            })
            .await
    }
    pub async fn records_by_sso_user_id_in(
        &self,
        identities: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_sso_user_id_in(db, identities).await
                    })
            })
            .await
    }
    pub async fn count_listed_users(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_UserTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_listed_users(db, criteria).await
                    })
            })
            .await
    }

    pub async fn listed_users(
        &self,
        criteria: &serde_json::value::RawValue,
        ordering: &[String],
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::listed_users(db, criteria, ordering, take, skip).await
                    })
            })
            .await
    }

    pub async fn sorted_user_ids(
        &self,
        input: SortedUserIdsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::sorted_user_ids(db, input).await,
                )
            })
            .await
    }
    pub async fn lock_all_users(&self) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_all_users(db).await,
                )
            })
            .await
    }

    pub async fn patch_all_users(
        &self,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::patch_all_users(db, changes).await,
                )
            })
            .await
    }

    pub async fn patch_user_windows(
        &self,
        user_ids: &[String],
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::patch_user_windows(db, user_ids, changes).await,
                )
            })
            .await
    }

    pub async fn patch_scim_user(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::patch_scim_user(db, user_id, changes).await,
                )
            })
            .await
    }

    pub async fn scim_identities(
        &self,
        ids: &[String],
        subjects: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::scim_identities(db, ids, subjects).await
                    })
            })
            .await
    }

    pub async fn scim_member_candidates(
        &self,
        subject: &str,
        take: Option<i64>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::scim_member_candidates(db, subject, take).await
                    })
            })
            .await
    }

    pub async fn lock_roster_users(&self, user_ids: &[String]) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_roster_users(db, user_ids).await,
                )
            })
            .await
    }

    pub async fn set_scim_roles(
        &self,
        role: &str,
        user_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::set_scim_roles(db, role, user_ids).await,
                )
            })
            .await
    }
    pub async fn lock_deleted_team_members(
        &self,
        team_ids: &[String],
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_deleted_team_members(db, team_ids).await,
                )
            })
            .await
    }

    pub async fn strip_deleted_teams(&self, team_ids: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::strip_deleted_teams(db, team_ids).await,
                )
            })
            .await
    }
    pub async fn missing_team(
        &self,
        user_ids: &[String],
        team_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::missing_team(db, user_ids, team_id).await
                    })
            })
            .await
    }

    pub async fn append_team_if_missing(
        &self,
        user_ids: &[String],
        team_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::append_team_if_missing(db, user_ids, team_id).await,
                )
            })
            .await
    }

    pub async fn detach_team(
        &self,
        team_id: &str,
        user_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::detach_team(db, team_id, user_ids).await,
                )
            })
            .await
    }

    pub async fn delete_rows_by_user_id_in(
        &self,
        user_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_user_id_in(db, user_ids).await,
                )
            })
            .await
    }

    pub async fn users_by_ids_or_exact_emails(
        &self,
        user_ids: &[String],
        emails: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::users_by_ids_or_exact_emails(db, user_ids, emails).await
                    })
            })
            .await
    }

    pub async fn users_by_exact_emails(
        &self,
        emails: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::users_by_exact_emails(db, emails).await
                    })
            })
            .await
    }

    pub async fn lock_new_user_ids(&self, user_ids: &[String]) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_new_user_ids(db, user_ids).await,
                )
            })
            .await
    }

    pub async fn set_teams(
        &self,
        user_id: &str,
        teams: &[String],
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_teams(db, user_id, teams).await,
                )
            })
            .await
    }

    pub async fn create_users(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_users(db, rows).await,
                )
            })
            .await
    }
    pub async fn update_uncapped_user(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_uncapped_user(db, user_id, changes).await,
                )
            })
            .await
    }

    pub async fn lock_user_rollover(
        &self,
        user_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_user_rollover(db, user_id).await,
                )
            })
            .await
    }

    pub async fn lock_user_window_settings(
        &self,
        row_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_user_window_settings(db, row_id).await,
                )
            })
            .await
    }
    pub async fn records_by_teams_has(
        &self,
        teams_has: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_teams_has(db, teams_has).await
                    })
            })
            .await
    }

    pub async fn records_by_organization_id(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_UserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id(db, organization_id).await
                    })
            })
            .await
    }

    pub async fn delete_by_user_id(
        &self,
        user_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_UserTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_user_id(db, user_id).await,
                )
            })
            .await
    }

    pub async fn update_user(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_UserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_user(db, user_id, changes).await,
                )
            })
            .await
    }
}

/// The fill, then, when it filled nothing, the stored row in a statement of its own, since a fill that waited on a
/// concurrent one cannot see the email that one committed.
pub(super) async fn backfill_once(
    connections: &mut impl Connections,
    user_id: &str,
    user_email: &str,
    links_any_user: bool,
) -> Result<Option<User>, litellm_db::Error> {
    let filled = connections
        .with(Side::Writer, async |db| {
            queries::fill_missing_user_email(db, user_id, user_email, links_any_user).await
        })
        .await?;
    if filled.is_some() {
        return Ok(filled);
    }
    connections
        .with(Side::Writer, async |db| {
            queries::find_user_with_stored_email(db, user_id, user_email, links_any_user).await
        })
        .await
}

/// The insert, then on a conflict the read a later sign-in would make, in a statement of its own because the
/// insert cannot see a row committed after it began.
pub(super) async fn insert_once(
    connections: &mut impl Connections,
    sign_in: &SignIn,
    defaults: &NewUserDefaults,
) -> Result<Inserted<User>, litellm_db::Error> {
    let sso_user_id = sign_in
        .sso_user_id
        .as_deref()
        .filter(|_| !sign_in.links_any_user);
    let new_user = queries::NewUser {
        user_id: &sign_in.user_id,
        user_email: sign_in.user_email.as_deref(),
        email_may_be_shared: sign_in.links_any_user,
        sso_user_id,
        defaults,
    };
    let created = connections
        .with(Side::Writer, async |db| {
            queries::insert_user(db, &new_user).await
        })
        .await?;
    if let Some(user) = created {
        return Ok(Inserted::Created(user));
    }
    connections
        .with(Side::Writer, async |db| {
            queries::find_user(db, Some(&sign_in.user_id), sso_user_id).await
        })
        .await
        .map(Inserted::Conflict)
}

/// What a resolve found, whether it linked the sign-in's SSO id in line, and the link it leaves for the
/// background under `links_any_user`.
pub(super) struct Resolved {
    pub user: Option<User>,
    pub linked: bool,
    pub link_later: Option<(String, String)>,
}

impl From<Option<User>> for Resolved {
    fn from(user: Option<User>) -> Self {
        Self {
            user,
            linked: false,
            link_later: None,
        }
    }
}

/// The id or SSO id match, linking the requested id as its own SSO id when the sign-in carries it, else the email
/// match.
pub(super) async fn resolve_once(
    connections: &mut impl Connections,
    sign_in: &SignIn,
    side: Side,
) -> Result<Resolved, litellm_db::Error> {
    let found = connections
        .with(side, async |db| {
            queries::find_user(db, Some(&sign_in.user_id), sign_in.sso_user_id.as_deref()).await
        })
        .await?;
    match found {
        Some(user) if user.user_id == sign_in.user_id => {
            if user.sso_user_id.is_none()
                && sign_in.sso_user_id.as_deref() == Some(user.user_id.as_str())
                && !sign_in.links_any_user
            {
                let linked = connections
                    .with(Side::Writer, async |db| {
                        queries::link_null_sso_user_id(db, &user.user_id, &user.user_id).await
                    })
                    .await?;
                return Ok(Resolved {
                    linked,
                    ..Some(user).into()
                });
            }
            Ok(Some(user).into())
        }
        Some(user) => Ok(Some(user).into()),
        None => resolve_by_email(connections, sign_in).await,
    }
}

/// The id or SSO id match, else the email match, with nothing linked.
pub(super) async fn find_once(
    connections: &mut impl Connections,
    sign_in: &SignIn,
    side: Side,
) -> Result<Option<User>, litellm_db::Error> {
    let found = connections
        .with(side, async |db| {
            queries::find_user(db, Some(&sign_in.user_id), sign_in.sso_user_id.as_deref()).await
        })
        .await?;
    let (None, Some((user_email, unlinked_only))) = (&found, email_match(sign_in)) else {
        return Ok(found);
    };
    connections
        .with(side, async |db| {
            queries::find_user_by_email(db, user_email, unlinked_only).await
        })
        .await
}

/// The email a sign-in may be matched by, and whether only a row with no SSO id matches it, which holds for a
/// sign-in that carries an SSO id. `None` without an email or with an unverified one.
fn email_match(sign_in: &SignIn) -> Option<(&str, bool)> {
    let user_email = sign_in.user_email.as_deref()?;
    (sign_in.links_any_user || sign_in.email_verified != Some(false)).then_some((
        user_email,
        !sign_in.links_any_user && sign_in.sso_user_id.is_some(),
    ))
}

/// A user with no row for the requested id or SSO id, found by email unless the email is unverified. With an SSO
/// id, only an unlinked row matches, and it is linked only if no other sign-in linked that SSO id first.
async fn resolve_by_email(
    connections: &mut impl Connections,
    sign_in: &SignIn,
) -> Result<Resolved, litellm_db::Error> {
    let Some((user_email, unlinked_only)) = email_match(sign_in) else {
        return Ok(None.into());
    };
    let by_email = connections
        .with(Side::Read, async |db| {
            queries::find_user_by_email(db, user_email, unlinked_only).await
        })
        .await?;
    let Some(sso_user_id) = &sign_in.sso_user_id else {
        return Ok(by_email.into());
    };
    if sign_in.links_any_user {
        let link_later = by_email
            .as_ref()
            .map(|user| (user.user_id.clone(), sso_user_id.clone()));
        return Ok(Resolved {
            user: by_email,
            linked: false,
            link_later,
        });
    }
    if let Some(mut user) = by_email {
        let linked = connections
            .with(Side::Writer, async |db| {
                queries::link_null_sso_user_id(db, &user.user_id, sso_user_id).await
            })
            .await?;
        if linked {
            user.sso_user_id = Some(sso_user_id.clone());
            return Ok(Resolved {
                linked,
                ..Some(user).into()
            });
        }
    }
    connections
        .with(Side::Writer, async |db| {
            queries::find_user(db, None, Some(sso_user_id)).await
        })
        .await
        .map(Resolved::from)
}

#[derive(Clone, Copy)]
pub struct SortedUserIdsParams<'a> {
    pub role: Option<&'a str>,
    pub ids: Option<&'a [String]>,
    pub user_email: Option<&'a str>,
    pub team: Option<&'a str>,
    pub all_subjects: bool,
    pub sso_ids: &'a [String],
    pub org_ids: &'a [String],
    pub search: Option<&'a str>,
    pub take: i64,
    pub skip: i64,
    pub excluded_team: &'a str,
    pub sort_key: &'a str,
}

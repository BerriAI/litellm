#[derive(
    Clone, Debug, PartialEq, Eq, Hash, strum::EnumString, strum::Display, strum::VariantArray,
)]
pub enum CustomerScope {
    #[strum(serialize = "customer_org")]
    Organization,
    #[strum(serialize = "customer_team")]
    Team,
    #[strum(serialize = "customer_member")]
    Member,
    #[strum(serialize = "app")]
    App,
    #[strum(serialize = "app_customer_org")]
    AppOrganization,
    #[strum(serialize = "app_customer_member")]
    AppMember,
    #[strum(serialize = "app_group")]
    AppGroup,
    #[strum(serialize = "app_group_customer_org")]
    AppGroupOrganization,
}

const FLOOR_PREFIX: &str = "spend_db_floor:";
const RESEND_PREFIX: &str = "spend_reset:";

/// One budget's spend counter. `parse` and `key` round-trip Python's `spend:*` keys exactly.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SpendCounter {
    /// The charges-only twin of a key, team, user, org or end user lifetime counter, which budget
    /// holds never touch: `spend:committed:` and the twin's key past its `spend:`.
    Committed(Box<SpendCounter>),
    Key {
        token: String,
        window: Option<String>,
    },
    Team {
        team_id: String,
        window: Option<String>,
    },
    TeamMember {
        user_id: String,
        team_id: String,
    },
    CustomerWindow {
        scope: CustomerScope,
        entity_id: String,
        window: String,
    },
    User(String),
    UserWindow {
        user_id: String,
        window: String,
    },
    EndUser(String),
    Org(String),
    Tag(String),
    Project(String),
    ModelAccessGroup(String),
    ShadowEval(String),
    CustomerOrg(String),
    CustomerTeam(String),
    CustomerMember(String),
    App(String),
    AppCustomerOrg(String),
    AppCustomerMember(String),
    AppGroup(String),
    AppGroupCustomerOrg(String),
}

#[derive(Debug, thiserror::Error)]
#[error("{0:?} is not a spend counter")]
pub struct NotASpendCounter(pub String);

impl SpendCounter {
    pub fn key(&self) -> String {
        let windowed = |scope: &str, id: &str, window: &Option<String>| match window {
            Some(window) => format!("spend:{scope}:{id}:window:{window}"),
            None => format!("spend:{scope}:{id}"),
        };
        match self {
            Self::Committed(counter) => {
                format!("spend:committed:{}", &counter.key()["spend:".len()..])
            }
            Self::Key { token, window } => windowed("key", token, window),
            Self::Team { team_id, window } => windowed("team", team_id, window),
            Self::TeamMember { user_id, team_id } => format!(
                "spend:team_member:{user_id}:{}",
                team_id.replace('%', "%25").replace(':', "%3A")
            ),
            Self::CustomerWindow {
                scope,
                entity_id,
                window,
            } => {
                format!("spend:{scope}:{entity_id}:window:{window}")
            }
            Self::User(id) => format!("spend:user:{id}"),
            Self::UserWindow { user_id, window } => format!("spend:user_window:{user_id}:{window}"),
            Self::EndUser(id) => format!("spend:end_user:{id}"),
            Self::Org(id) => format!("spend:org:{id}"),
            Self::Tag(name) => format!("spend:tag:{name}"),
            Self::Project(id) => format!("spend:project:{id}"),
            Self::ModelAccessGroup(name) => format!("spend:model_access_group:{name}"),
            Self::ShadowEval(job_id) => format!("spend:shadow_eval:{job_id}"),
            Self::CustomerOrg(id) => format!("spend:customer_org:{id}"),
            Self::CustomerTeam(id) => format!("spend:customer_team:{id}"),
            Self::CustomerMember(id) => format!("spend:customer_member:{id}"),
            Self::App(id) => format!("spend:app:{id}"),
            Self::AppCustomerOrg(id) => format!("spend:app_customer_org:{id}"),
            Self::AppCustomerMember(id) => format!("spend:app_customer_member:{id}"),
            Self::AppGroup(id) => format!("spend:app_group:{id}"),
            Self::AppGroupCustomerOrg(id) => format!("spend:app_group_customer_org:{id}"),
        }
    }

    /// The charges-only twin of a key, team, user, org or end user lifetime counter; `None` for any
    /// other counter, which has no twin.
    pub fn committed_twin(self) -> Option<Self> {
        matches!(
            self,
            Self::Key { window: None, .. }
                | Self::Team { window: None, .. }
                | Self::User(_)
                | Self::Org(_)
                | Self::EndUser(_)
        )
        .then(|| Self::Committed(Box::new(self)))
    }

    /// The key Redis and memory hold this counter under. A team member whose user id has no `:`
    /// or `%` is held under the unescaped key every release before the escaped `key` wrote, so
    /// pods on both sides of an upgrade count that member's spend in one place. That key splits
    /// back into its ids at the first `:`, so no two members share it. Any other user id would
    /// make it ambiguous, so that member is held with both ids escaped, which always puts a `%`
    /// before the first `:` and so never matches an unescaped key. `key` stays the form that
    /// parses back to its ids.
    pub fn stored_key(&self) -> String {
        match self {
            Self::TeamMember { user_id, team_id } if user_id.contains([':', '%']) => {
                format!("spend:team_member:{}:{}", escape(user_id), escape(team_id))
            }
            Self::TeamMember { user_id, team_id } => {
                format!("spend:team_member:{user_id}:{team_id}")
            }
            _ => self.key(),
        }
    }

    /// `spend_db_floor:{key}`, where a process keeps the spend it last read from the counter's
    /// row for a few seconds.
    pub fn floor_key(&self) -> String {
        format!("{FLOOR_PREFIX}{}", self.key())
    }

    /// What a worker broadcasts when Redis refused its spend reset of this counter, so every worker
    /// that hears it sends the reset again once Redis takes writes.
    pub fn resend_key(&self) -> String {
        format!("{RESEND_PREFIX}{}", self.key())
    }

    /// The counter a `spend_reset:` broadcast asks to reset again.
    pub fn parse_resend(key: &str) -> Result<Self, NotASpendCounter> {
        key.strip_prefix(RESEND_PREFIX)
            .ok_or_else(|| NotASpendCounter(key.to_owned()))
            .and_then(Self::parse)
    }

    /// The counter a `spend_db_floor:` key keeps the row's spend for.
    pub fn parse_floor(key: &str) -> Result<Self, NotASpendCounter> {
        key.strip_prefix(FLOOR_PREFIX)
            .ok_or_else(|| NotASpendCounter(key.to_owned()))
            .and_then(Self::parse)
    }

    pub fn parse(key: &str) -> Result<Self, NotASpendCounter> {
        let invalid = || NotASpendCounter(key.to_owned());
        let rest = key.strip_prefix("spend:").ok_or_else(invalid)?;
        if let Some(twin) = rest.strip_prefix("committed:") {
            return Self::parse(&format!("spend:{twin}"))
                .ok()
                .and_then(Self::committed_twin)
                .ok_or_else(invalid);
        }
        let (scope, id) = rest.split_once(':').ok_or_else(invalid)?;
        if let Ok(scope) = scope.parse::<CustomerScope>() {
            return match id.rsplit_once(":window:") {
                Some((entity_id, window)) if !entity_id.is_empty() && !window.is_empty() => {
                    Ok(Self::CustomerWindow {
                        scope,
                        entity_id: entity_id.to_owned(),
                        window: window.to_owned(),
                    })
                }
                Some(_) => Err(invalid()),
                None => Ok(match scope {
                    CustomerScope::Organization => Self::CustomerOrg(id.to_owned()),
                    CustomerScope::Team => Self::CustomerTeam(id.to_owned()),
                    CustomerScope::Member => Self::CustomerMember(id.to_owned()),
                    CustomerScope::App => Self::App(id.to_owned()),
                    CustomerScope::AppOrganization => Self::AppCustomerOrg(id.to_owned()),
                    CustomerScope::AppMember => Self::AppCustomerMember(id.to_owned()),
                    CustomerScope::AppGroup => Self::AppGroup(id.to_owned()),
                    CustomerScope::AppGroupOrganization => Self::AppGroupCustomerOrg(id.to_owned()),
                }),
            };
        }
        let windowed = || match id.rsplit_once(":window:") {
            Some((id, window)) if !window.is_empty() => (id.to_owned(), Some(window.to_owned())),
            _ => (id.to_owned(), None),
        };
        Ok(match scope {
            "key" => {
                let (token, window) = windowed();
                Self::Key { token, window }
            }
            "team" => {
                let (team_id, window) = windowed();
                Self::Team { team_id, window }
            }
            "team_member" => {
                let (user_id, team_id) = id.rsplit_once(':').ok_or_else(invalid)?;
                Self::TeamMember {
                    user_id: user_id.to_owned(),
                    team_id: team_id.replace("%3A", ":").replace("%25", "%"),
                }
            }
            "user" => Self::User(id.to_owned()),
            "user_window" => match id.rsplit_once(':') {
                Some((user_id, window)) if !user_id.is_empty() && !window.is_empty() => {
                    Self::UserWindow {
                        user_id: user_id.to_owned(),
                        window: window.to_owned(),
                    }
                }
                _ => return Err(invalid()),
            },
            "end_user" => Self::EndUser(id.to_owned()),
            "org" => Self::Org(id.to_owned()),
            "tag" => Self::Tag(id.to_owned()),
            "project" => Self::Project(id.to_owned()),
            "model_access_group" => Self::ModelAccessGroup(id.to_owned()),
            "shadow_eval" => Self::ShadowEval(id.to_owned()),
            _ => return Err(invalid()),
        })
    }
}
fn escape(id: &str) -> String {
    id.replace('%', "%25").replace(':', "%3A")
}

#[cfg(test)]
mod tests {
    use super::SpendCounter;
    use rstest::rstest;

    #[rstest]
    #[case::member("spend:customer_member:member%3A1:window:1mo@2026-11-01T05:30:00+00:00")]
    #[case::team("spend:customer_team:team:window:12mo@2026-01-01T05:30:00+00:00")]
    #[case::organization("spend:customer_org:org:window:1mo@2026-11-01T00:00:00+00:00")]
    #[case::lifetime_organization("spend:customer_org:tenant:lifetime")]
    #[case::period_team("spend:customer_team:tenant:team:2026-01-01T00:00:00+00:00")]
    #[case::lifetime_member("spend:customer_member:user@example.com:lifetime")]
    #[case::app("spend:app:application:lifetime")]
    #[case::app_organization("spend:app_customer_org:application:org:lifetime")]
    #[case::app_member("spend:app_customer_member:application:member:lifetime")]
    #[case::app_window("spend:app:application:window:1mo@2026-11-01T00:00:00+00:00")]
    #[case::app_org_window(
        "spend:app_customer_org:application%3Aorg:window:1mo@2026-11-01T00:00:00+00:00"
    )]
    #[case::app_member_window(
        "spend:app_customer_member:application%3Amember:window:12mo@2026-01-01T00:00:00+00:00"
    )]
    #[case::app_group("spend:app_group:group:lifetime")]
    #[case::app_group_org("spend:app_group_customer_org:group:org:lifetime")]
    #[case::app_group_window("spend:app_group:group:window:1mo@2026-11-01T00:00:00+00:00")]
    #[case::app_group_org_window(
        "spend:app_group_customer_org:group%3Aorg:window:1mo@2026-11-01T00:00:00+00:00"
    )]
    fn customer_counter_keys_round_trip(#[case] key: &str) {
        assert_eq!(
            SpendCounter::parse(key).expect("customer counter").key(),
            key
        );
    }

    #[rstest]
    #[case::key("spend:key:k", Some("spend:committed:key:k"))]
    #[case::team("spend:team:t", Some("spend:committed:team:t"))]
    #[case::user("spend:user:u", Some("spend:committed:user:u"))]
    #[case::org("spend:org:o", Some("spend:committed:org:o"))]
    #[case::end_user("spend:end_user:e", Some("spend:committed:end_user:e"))]
    #[case::key_window("spend:key:k:window:1d", None)]
    #[case::user_window("spend:user_window:u:1d", None)]
    #[case::tag("spend:tag:t", None)]
    #[case::team_member("spend:team_member:u:t", None)]
    fn committed_twins_exist_only_for_lifetime_entity_counters(
        #[case] key: &str,
        #[case] twin: Option<&str>,
    ) {
        let committed = SpendCounter::parse(key).unwrap().committed_twin();
        assert_eq!(committed.as_ref().map(SpendCounter::key).as_deref(), twin);
        if let Some(twin) = twin {
            assert_eq!(SpendCounter::parse(twin).ok(), committed);
        }
    }

    #[rstest]
    #[case::plain("u", "team", "spend:team_member:u:team")]
    #[case::colon_team("u", "idp:group", "spend:team_member:u:idp:group")]
    #[case::percent_team("u", "a%3Ab", "spend:team_member:u:a%3Ab")]
    #[case::colon_user("u:idp", "group", "spend:team_member:u%3Aidp:group")]
    #[case::colon_user_and_team("u:a", "b:c", "spend:team_member:u%3Aa:b%3Ac")]
    #[case::percent_user("u%3Aidp", "group", "spend:team_member:u%253Aidp:group")]
    fn team_member_counters_are_stored_under_the_key_older_releases_wrote(
        #[case] user_id: &str,
        #[case] team_id: &str,
        #[case] stored: &str,
    ) {
        let counter = SpendCounter::TeamMember {
            user_id: user_id.to_owned(),
            team_id: team_id.to_owned(),
        };
        assert_eq!(counter.stored_key(), stored);
    }

    #[rstest]
    #[case::colon_moves_between_ids(("u:a", "b"), ("u", "a:b"))]
    #[case::escaped_looking_user(("u:a", "b"), ("u%3Aa", "b"))]
    #[case::escaped_looking_team(("u", "a:b"), ("u", "a%3Ab"))]
    #[case::percent_user(("u%3Aa", "b"), ("u%253Aa", "b"))]
    fn no_two_team_members_are_stored_under_one_key(
        #[case] one: (&str, &str),
        #[case] other: (&str, &str),
    ) {
        let [one, other] = [one, other].map(|(user_id, team_id)| SpendCounter::TeamMember {
            user_id: user_id.to_owned(),
            team_id: team_id.to_owned(),
        });
        assert_ne!(one.stored_key(), other.stored_key());
    }

    #[rstest]
    #[case::plain("user@example.com", "team", "spend:team_member:user@example.com:team")]
    #[case::colon_team("u", "idp:group", "spend:team_member:u:idp%3Agroup")]
    #[case::colon_user("idp:user", "team", "spend:team_member:idp:user:team")]
    #[case::percent_team("u", "a%3Ab", "spend:team_member:u:a%253Ab")]
    fn team_member_keys_round_trip_ids_with_colons(
        #[case] user_id: &str,
        #[case] team_id: &str,
        #[case] key: &str,
    ) {
        let counter = SpendCounter::TeamMember {
            user_id: user_id.to_owned(),
            team_id: team_id.to_owned(),
        };
        assert_eq!(counter.key(), key);
        assert_eq!(SpendCounter::parse(key).unwrap(), counter);
    }

    #[rstest]
    #[case::no_identity("spend:customer_team::window:1mo")]
    #[case::empty_window("spend:customer_org:org:window:")]
    #[case::committed("spend:committed:customer_member:member:window:1mo")]
    fn rejects_invalid_customer_window(#[case] key: &str) {
        assert!(SpendCounter::parse(key).is_err());
    }
}

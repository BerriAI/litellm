//! Opt-in proxy identity for Bedrock's STS session attribution.

use std::{
    collections::{HashMap, HashSet},
    sync::{LazyLock, Mutex},
};

use fancy_regex::Regex;
use litellm_auth::AwsParams;

pub const REQUIRE_SESSION_ATTRIBUTION: &str = "bedrock_require_session_attribution";
/// Configured attribution fields and the request's string-valued proxy identity.
#[derive(Default)]
pub struct SessionIdentity {
    pub tag_fields: Vec<String>,
    pub name_fields: Vec<String>,
    pub metadata: HashMap<String, String>,
    pub litellm_metadata: HashMap<String, String>,
}

static TAG_TEXT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A[\p{L}\p{Z}\p{N}_.:/=+\-@]+\z").expect("constant STS tag pattern")
});
static SESSION_NAME: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A[a-zA-Z0-9_+=,.@-]{2,64}\z").expect("constant STS session name pattern")
});

const CALLER_SUPPLIED_FIELDS: [&str; 1] = ["user_api_key_end_user_id"];

fn identity<'a>(params: &'a SessionIdentity, field: &str) -> Option<&'a str> {
    if !field.starts_with("user_api_key_") || CALLER_SUPPLIED_FIELDS.contains(&field) {
        return None;
    }
    [&params.metadata, &params.litellm_metadata]
        .into_iter()
        .find_map(|source| {
            source
                .get(field)
                .map(String::as_str)
                .filter(|value| !value.is_empty())
        })
}

type WarnedRoleFields = HashSet<(String, Vec<String>)>;

static UNAPPLIED_TAG_FIELDS_WARNED: LazyLock<Mutex<WarnedRoleFields>> =
    LazyLock::new(Mutex::default);

const UNAPPLIED_TAG_FIELDS_WARNED_CAP: usize = 1024;

fn warn_identity_tags_not_applied(role: &str, fields: &[String]) {
    let first = UNAPPLIED_TAG_FIELDS_WARNED
        .lock()
        .map(|mut warned| {
            if warned.len() >= UNAPPLIED_TAG_FIELDS_WARNED_CAP {
                warned.clear();
            }
            warned.insert((role.to_owned(), fields.to_vec()))
        })
        .unwrap_or(true);
    if first {
        tracing::warn!(
            "bedrock_session_tag_fields {fields:?} are not applied to role {role}, because this deployment sets \
             aws_web_identity_token. Caller tags only reach AWS on deployments that assume the role with AssumeRole \
             and no web identity token."
        );
    }
}

pub fn session_identity(
    aws: &AwsParams,
    params: &SessionIdentity,
    env: &dyn Fn(&str) -> Option<String>,
) -> AwsParams {
    let role = aws.aws_role_name.clone().or_else(|| env("AWS_ROLE_NAME"));
    let web_identity =
        aws.aws_web_identity_token.is_some() || env("AWS_WEB_IDENTITY_TOKEN").is_some();
    let unapplied_fields: Vec<String> = params
        .tag_fields
        .iter()
        .filter(|field| {
            field.starts_with("user_api_key_") && !CALLER_SUPPLIED_FIELDS.contains(&field.as_str())
        })
        .cloned()
        .collect();
    if let Some(role) = role.as_deref().filter(|_| web_identity)
        && !unapplied_fields.is_empty()
    {
        warn_identity_tags_not_applied(role, &unapplied_fields);
    }
    if role.is_none() || web_identity {
        return aws.clone();
    }
    let mut tags = aws.aws_session_tags.clone().unwrap_or_default();
    let mut keys: HashSet<String> = tags.iter().map(|tag| tag.key.to_lowercase()).collect();
    for field in &params.tag_fields {
        let Some(value) = identity(params, field) else {
            continue;
        };
        if tags.len() >= 50
            || keys.contains(&field.to_lowercase())
            || field.chars().count() > 128
            || value.chars().count() > 256
            || !TAG_TEXT.is_match(field).unwrap_or(false)
            || !TAG_TEXT.is_match(value).unwrap_or(false)
        {
            continue;
        }
        keys.insert(field.to_lowercase());
        tags.push(litellm_auth::AwsSessionTag {
            key: field.to_owned(),
            value: value.to_owned(),
        });
    }
    let session_name = aws
        .aws_session_name
        .clone()
        .or_else(|| env("AWS_SESSION_NAME"))
        .or_else(|| {
            params
                .name_fields
                .iter()
                .filter_map(|field| identity(params, field))
                .find(|value| SESSION_NAME.is_match(value).unwrap_or(false))
                .map(str::to_owned)
        });
    AwsParams {
        aws_session_tags: if tags.is_empty() {
            aws.aws_session_tags.clone()
        } else {
            Some(tags)
        },
        aws_session_name: session_name,
        ..aws.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use litellm_auth::AwsSessionTag;
    use rstest::{fixture, rstest};

    #[fixture]
    fn aws() -> AwsParams {
        AwsParams {
            aws_role_name: Some("arn:aws:iam::123456789012:role/invocation".into()),
            ..Default::default()
        }
    }

    #[rstest]
    #[case::unicode("équipe 東京 42".into(), true)]
    #[case::punctuation("agent_.:/=+-@".into(), true)]
    #[case::max_length("x".repeat(256), true)]
    #[case::too_long("x".repeat(257), false)]
    #[case::empty("".into(), false)]
    #[case::invalid("agent!".into(), false)]
    #[case::newline("agent\nname".into(), false)]
    fn derived_tags_keep_only_valid_unmodified_values(
        aws: AwsParams,
        #[case] value: String,
        #[case] valid: bool,
    ) {
        let identity = SessionIdentity {
            tag_fields: vec!["user_api_key_alias".into()],
            metadata: [("user_api_key_alias".into(), value.clone())].into(),
            ..Default::default()
        };
        let result = session_identity(&aws, &identity, &|_| None);
        let expected = valid.then_some(vec![AwsSessionTag {
            key: "user_api_key_alias".into(),
            value,
        }]);
        assert_eq!(result.aws_session_tags, expected);
    }

    #[rstest]
    #[case::first("agent-one".into(), "agent-one")]
    #[case::too_short("a".into(), "agent-two")]
    #[case::too_long("x".repeat(65), "agent-two")]
    #[case::unicode("équipe".into(), "agent-two")]
    #[case::invalid("agent/name".into(), "agent-two")]
    #[case::empty("".into(), "agent-two")]
    fn names_use_the_first_valid_fallback(
        aws: AwsParams,
        #[case] first: String,
        #[case] expected: &str,
    ) {
        let identity = SessionIdentity {
            name_fields: vec!["user_api_key_user_id".into(), "user_api_key_alias".into()],
            litellm_metadata: [
                ("user_api_key_user_id".into(), first),
                ("user_api_key_alias".into(), "agent-two".into()),
            ]
            .into(),
            ..Default::default()
        };
        assert_eq!(
            session_identity(&aws, &identity, &|_| None)
                .aws_session_name
                .as_deref(),
            Some(expected)
        );
    }

    #[rstest]
    #[case::static_conflict(1)]
    #[case::full_budget(50)]
    fn static_tags_win_and_never_exceed_the_budget(mut aws: AwsParams, #[case] count: usize) {
        let static_tags: Vec<_> = (0..count)
            .map(|index| AwsSessionTag {
                key: if index == 0 {
                    "USER_API_KEY_ALIAS".into()
                } else {
                    format!("static-{index}")
                },
                value: "deployment".into(),
            })
            .collect();
        aws.aws_session_tags = Some(static_tags.clone());
        let identity = SessionIdentity {
            tag_fields: vec!["user_api_key_alias".into()],
            metadata: [("user_api_key_alias".into(), "caller".into())].into(),
            ..Default::default()
        };
        assert_eq!(
            session_identity(&aws, &identity, &|_| None).aws_session_tags,
            Some(static_tags)
        );
    }

    #[rstest]
    #[case::explicit(Some("explicit"), Some("environment"), "explicit")]
    #[case::ambient(None, Some("environment"), "environment")]
    #[case::derived(None, None, "agent")]
    fn explicit_and_environment_names_win(
        mut aws: AwsParams,
        #[case] explicit: Option<&str>,
        #[case] ambient: Option<&str>,
        #[case] expected: &str,
    ) {
        aws.aws_session_name = explicit.map(str::to_owned);
        let identity = SessionIdentity {
            name_fields: vec!["user_api_key_alias".into()],
            metadata: [("user_api_key_alias".into(), "agent".into())].into(),
            ..Default::default()
        };
        let resolved = session_identity(&aws, &identity, &|key| {
            (key == "AWS_SESSION_NAME")
                .then_some(ambient)
                .flatten()
                .map(str::to_owned)
        });
        assert_eq!(resolved.aws_session_name.as_deref(), Some(expected));
    }

    #[rstest]
    fn caller_supplied_end_user_id_is_never_used(aws: AwsParams) {
        let identity = SessionIdentity {
            tag_fields: vec!["user_api_key_end_user_id".into()],
            name_fields: vec!["user_api_key_end_user_id".into()],
            metadata: [("user_api_key_end_user_id".into(), "caller-chosen".into())].into(),
            ..Default::default()
        };
        let resolved = session_identity(&aws, &identity, &|_| None);
        assert_eq!(
            (resolved.aws_session_tags, resolved.aws_session_name),
            (None, None)
        );
    }

    #[derive(Clone, Default)]
    struct Warnings(std::sync::Arc<Mutex<Vec<String>>>);

    impl litellm_tracing::Sink for Warnings {
        fn is_enabled(&self, metadata: &litellm_tracing::Metadata<'_>) -> bool {
            *metadata.level() == litellm_tracing::Level::WARN
        }

        fn emit(&self, record: &litellm_tracing::Record) {
            self.0.lock().unwrap().push(record.message.clone());
        }
    }

    #[rstest]
    #[case::web_identity(
        "web-identity",
        Some("oidc/file/token"),
        Some("session"),
        "user_api_key_team_id",
        1,
        None
    )]
    #[case::web_identity_without_session_name(
        "no-session-name",
        Some("oidc/file/token"),
        None,
        "user_api_key_team_id",
        1,
        None
    )]
    #[case::fields_that_never_become_tags(
        "never-tags",
        Some("oidc/file/token"),
        Some("session"),
        "spend_logs_metadata",
        0,
        None
    )]
    #[case::caller_supplied_field(
        "caller-supplied",
        Some("oidc/file/token"),
        Some("session"),
        "user_api_key_end_user_id",
        0,
        None
    )]
    #[case::assume_role("assume-role", None, Some("session"), "user_api_key_team_id", 0, Some(vec![AwsSessionTag {
        key: "user_api_key_team_id".into(),
        value: "team-growth".into(),
    }]))]
    fn identity_tags_skipped_on_web_identity_warn_once_per_role(
        #[case] role_suffix: &str,
        #[case] token: Option<&str>,
        #[case] session_name: Option<&str>,
        #[case] field: &str,
        #[case] expected_warnings: usize,
        #[case] expected_tags: Option<Vec<AwsSessionTag>>,
    ) {
        let role = format!("arn:aws:iam::123456789012:role/identity-tags-{role_suffix}");
        let aws = AwsParams {
            aws_role_name: Some(role.clone()),
            aws_web_identity_token: token.map(str::to_owned),
            aws_session_name: session_name.map(str::to_owned),
            ..Default::default()
        };
        let identity = SessionIdentity {
            tag_fields: vec![field.into()],
            metadata: [(field.into(), "team-growth".into())].into(),
            ..Default::default()
        };
        let warnings = Warnings::default();

        let resolved = litellm_tracing::Logger::new(warnings.clone()).scope(|| {
            [
                session_identity(&aws, &identity, &|_| None),
                session_identity(&aws, &identity, &|_| None),
            ]
        });

        assert!(
            resolved
                .iter()
                .all(|params| params.aws_session_tags == expected_tags)
        );
        let logged = warnings.0.lock().unwrap().clone();
        let unapplied: Vec<&String> = logged
            .iter()
            .filter(|line| line.contains("bedrock_session_tag_fields"))
            .collect();
        assert_eq!(unapplied.len(), expected_warnings, "{logged:?}");
        assert!(
            unapplied
                .iter()
                .all(|line| line.contains(&role) && line.contains(&format!("\"{field}\""))),
            "{logged:?}"
        );
    }

    #[rstest]
    fn absent_role_does_not_add_attribution() {
        let identity = SessionIdentity {
            tag_fields: vec!["user_api_key_alias".into()],
            name_fields: vec!["user_api_key_alias".into()],
            metadata: [("user_api_key_alias".into(), "agent".into())].into(),
            ..Default::default()
        };
        let resolved = session_identity(&AwsParams::default(), &identity, &|_| None);
        assert_eq!(
            (resolved.aws_session_tags, resolved.aws_session_name),
            (None, None)
        );
    }
}

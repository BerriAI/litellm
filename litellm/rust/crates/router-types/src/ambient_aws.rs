/// `AWS_PARAM_AMBIENT_ENV_VARS` in litellm/types/llms/bedrock.py.
const AMBIENT_AWS_ENV_VARS: &[(&str, &str)] = &[
    ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
    ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
    ("aws_session_token", "AWS_SESSION_TOKEN"),
    ("aws_region_name", "AWS_REGION_NAME"),
    ("aws_session_name", "AWS_SESSION_NAME"),
    ("aws_profile_name", "AWS_PROFILE_NAME"),
    ("aws_role_name", "AWS_ROLE_NAME"),
    ("aws_web_identity_token", "AWS_WEB_IDENTITY_TOKEN"),
    ("aws_sts_endpoint", "AWS_STS_ENDPOINT"),
    ("aws_external_id", "AWS_EXTERNAL_ID"),
];

/// `names_ambient_aws_env_var` in litellm/types/llms/bedrock.py.
pub fn names_ambient_aws_env_var(param: &str, reference: &str) -> bool {
    reference
        .strip_prefix("os.environ/")
        .is_some_and(|name| AMBIENT_AWS_ENV_VARS.contains(&(param, name)))
}

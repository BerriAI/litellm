/// `AWS_PARAM_AMBIENT_ENV_VARS` in litellm/types/llms/bedrock.py.
const AMBIENT_AWS_ENV_VARS: &[(&str, &str)] = &[
    ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
    ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
    ("aws_region_name", "AWS_REGION_NAME"),
    ("aws_region_name", "AWS_REGION"),
    ("aws_profile_name", "AWS_PROFILE_NAME"),
    ("aws_role_name", "AWS_ROLE_NAME"),
];

/// `names_ambient_aws_env_var` in litellm/types/llms/bedrock.py.
pub fn names_ambient_aws_env_var(param: &str, reference: &str) -> bool {
    reference
        .strip_prefix("os.environ/")
        .is_some_and(|name| AMBIENT_AWS_ENV_VARS.contains(&(param, name)))
}

//! Connection settings libpq would honor that a SQLx connection cannot. A migration refuses them instead of
//! connecting with less than the URL or the environment asks for. `channel_binding=require` is the one main's
//! `prisma migrate deploy` enforces too, the rest it ignores.

use litellm_env::Lookup;
use url::Url;

use crate::Error;

/// Whether a parameter's value asks for something SQLx cannot do.
type Refuses = fn(&str) -> bool;

const PARAMETERS: [(&str, Refuses); 6] = [
    ("channel_binding", |value| value == "require"),
    ("require_auth", |_| true),
    ("gssencmode", |value| value == "require"),
    ("target_session_attrs", |value| value != "any"),
    ("service", |_| true),
    ("host", |value| value.contains(',')),
];

/// Variables SQLx reads on its own, which the proxy's Prisma connection never did.
const VARIABLES: [&str; 4] = ["PGOPTIONS", "PGSSLCERT", "PGSSLKEY", "PGSSLROOTCERT"];

/// Fails on the first setting of `url` or `environment` that a migration connection would not honor.
pub fn refuse_unenforceable(url: &str, environment: &dyn Lookup) -> Result<(), Error> {
    let refused = |setting: &'static str| Err(Error::Unenforceable { setting });
    if authority(url).contains(',') {
        return refused("host list");
    }
    let parsed = Url::parse(url).ok();
    let pairs = parsed.iter().flat_map(Url::query_pairs);
    for (key, value) in pairs.filter(|(_, value)| !value.is_empty()) {
        if let Some((name, _)) = PARAMETERS
            .iter()
            .find(|(name, refuses)| *name == key && refuses(&value))
        {
            return refused(name);
        }
    }
    if let Some(variable) = VARIABLES
        .into_iter()
        .find(|name| environment.truthy(name).is_some())
    {
        return refused(variable);
    }
    let has_password = parsed.as_ref().is_some_and(|url| url.password().is_some());
    if !has_password && environment.truthy("PGPASSWORD").is_some() {
        return refused("PGPASSWORD");
    }
    Ok(())
}

fn authority(url: &str) -> &str {
    let rest = url.split_once("://").map_or("", |(_, rest)| rest);
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    authority
        .rsplit_once('@')
        .map_or(authority, |(_, hosts)| hosts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    const BASE: &str = "postgresql://user:secret@db:5432/litellm";

    fn nothing(_: &str) -> Option<String> {
        None
    }

    fn refused(url: &str, environment: &dyn Lookup) -> Option<&'static str> {
        match refuse_unenforceable(url, environment) {
            Ok(()) => None,
            Err(Error::Unenforceable { setting }) => Some(setting),
            Err(other) => panic!("unexpected {other:?}"),
        }
    }

    #[rstest]
    #[case::plain("", None)]
    #[case::prisma_params("?schema=tenant&sslmode=require&sslaccept=strict&pgbouncer=true", None)]
    #[case::binding_preferred("?channel_binding=prefer", None)]
    #[case::binding_required("?channel_binding=require", Some("channel_binding"))]
    #[case::require_auth("?require_auth=scram-sha-256", Some("require_auth"))]
    #[case::gss_preferred("?gssencmode=prefer", None)]
    #[case::gss_required("?gssencmode=require", Some("gssencmode"))]
    #[case::any_session("?target_session_attrs=any", None)]
    #[case::read_write("?target_session_attrs=read-write", Some("target_session_attrs"))]
    #[case::service("?service=prod", Some("service"))]
    #[case::host_parameter_list("?host=a,b", Some("host"))]
    #[case::empty_value("?require_auth=", None)]
    fn refuses_parameters_sqlx_cannot_enforce(#[case] query: &str, #[case] setting: Option<&str>) {
        assert_eq!(refused(&format!("{BASE}{query}"), &nothing), setting);
    }

    #[rstest]
    #[case::host_list("postgresql://user:secret@a:5432,b:5432/litellm", Some("host list"))]
    #[case::comma_in_password("postgresql://user:se,cret@db/litellm", None)]
    fn refuses_libpq_host_lists(#[case] url: &str, #[case] setting: Option<&str>) {
        assert_eq!(refused(url, &nothing), setting);
    }

    #[rstest]
    #[case::options("PGOPTIONS", BASE, Some("PGOPTIONS"))]
    #[case::client_key("PGSSLKEY", BASE, Some("PGSSLKEY"))]
    #[case::password_without_url_password(
        "PGPASSWORD",
        "postgresql://user@db/litellm",
        Some("PGPASSWORD")
    )]
    #[case::password_with_url_password("PGPASSWORD", BASE, None)]
    #[case::unrelated("PGHOST", BASE, None)]
    fn refuses_environment_sqlx_would_apply(
        #[case] variable: &'static str,
        #[case] url: &str,
        #[case] setting: Option<&str>,
    ) {
        let environment = move |name: &str| (name == variable).then(|| "value".to_owned());
        assert_eq!(refused(url, &environment), setting);
    }
}

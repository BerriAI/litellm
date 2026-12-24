use std::{collections::HashMap, sync::Arc};

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use strum::VariantArray;

use super::{
    MissingRouteGroup,
    table::{FINE_TUNING_JOB_ROUTES, MANAGED_ID_PREFIX, RouteGroup},
    template::Template,
};

#[derive(Debug)]
pub(super) struct Entries {
    pub(super) routes: Box<[String]>,
    pub(super) templates: Box<[Template]>,
}

impl Entries {
    pub(super) fn matches(&self, route: &str) -> bool {
        self.templates
            .iter()
            .any(|template| template.matches(route))
    }

    fn matches_compiled(&self, route: &str) -> bool {
        let gemini_v1_action = is_gemini_v1_action(route);
        self.routes
            .iter()
            .zip(&self.templates)
            .filter(|(entry, _)| !gemini_v1_action || reaches_gemini_v1_action(route, entry))
            .any(|(_, template)| template.matches_compiled(route))
    }
}

const ROOT: &str = "/";
const V1_ROOT: &str = "/v1/";
const OPENAI_MODELS_ROUTE: &str = "/v1/models";
const UNVERSIONED_MODELS_ROUTE: &str = "/models";
const GEMINI_ACTIONS: [&str; 3] = [":countTokens", ":generateContent", ":streamGenerateContent"];

/// `GEMINI_V1_ACTION_ROUTE`: google-genai's default `/v1/models/{model}:<action>` inference path.
fn is_gemini_v1_action(route: &str) -> bool {
    is_gemini_action(route, OPENAI_MODELS_ROUTE)
}

/// A Gemini `{models_route}/{model}:<action>` inference path.
fn is_gemini_action(route: &str, models_route: &str) -> bool {
    route
        .strip_suffix('\n')
        .unwrap_or(route)
        .strip_prefix(models_route)
        .and_then(|rest| rest.strip_prefix('/'))
        .and_then(|rest| {
            GEMINI_ACTIONS
                .iter()
                .find_map(|action| rest.strip_suffix(action))
        })
        .is_some_and(|model| !model.contains('\n'))
}

/// `grants_reaching_route`: a grant narrower than `/v1/*` (`/v1/models`, `/v1/models/{model_id}`,
/// `/v1/model*`) only shares the Gemini v1 prefix, so Gemini inference needs its own route or
/// template, or a grant of all of `/v1`.
fn reaches_gemini_v1_action(route: &str, allowed: &str) -> bool {
    reaches_gemini_action(route, allowed, OPENAI_MODELS_ROUTE, V1_ROOT)
}

fn reaches_gemini_action(route: &str, allowed: &str, models_route: &str, root: &str) -> bool {
    allowed == route
        || is_gemini_action(allowed, models_route)
        || allowed
            .trim_end_matches('*')
            .strip_prefix(root)
            .is_none_or(str::is_empty)
}

/// `LiteLLMRoutes` by member name, which the host hands in with its settings.
#[derive(Clone, Debug, Default)]
pub struct RouteGroups(Arc<HashMap<String, Entries>>);

/// An operator's route list paired with the groups its entries may name, so the list is only ever
/// read through `_allowed_routes_check`.
#[derive(Clone, Copy, Debug)]
pub struct RouteAllowlist<'a> {
    entries: &'a [String],
    groups: &'a RouteGroups,
}

impl<'a> RouteAllowlist<'a> {
    pub fn permits(&self, route: &str) -> bool {
        self.groups.is_route_allowed(route, self.entries)
    }

    /// Whether a team may act for the route. This picks the team a request is limited and billed
    /// as and grants no route, so a group still lists a fine-tuning job read by the provider's id.
    pub fn lists_for_team(&self, route: &str) -> bool {
        self.groups.lists_route(route, self.entries)
    }

    pub fn entries(&self) -> &'a [String] {
        self.entries
    }

    /// `get_actual_routes`
    pub fn actual_routes(&self) -> Vec<String> {
        self.groups.actual_routes(self.entries)
    }

    /// `jwt_team_routes_grant_pass_through`: explicit paths and trailing-wildcard prefixes grant,
    /// group names and blanket entries (`*`, `/*`) never do.
    pub fn grants_pass_through(&self, route: &str) -> bool {
        self.entries
            .iter()
            .filter(|allowed| !allowed.trim_end_matches('*').trim_matches('/').is_empty())
            .any(|allowed| matches_wildcard(route, allowed))
    }
}

impl RouteGroups {
    /// Fails on a table without a group the core's rules read, so a group the host renames stops
    /// the settings build instead of reading as empty.
    pub fn new(
        groups: impl IntoIterator<Item = (String, Vec<String>)>,
    ) -> Result<Self, MissingRouteGroup> {
        let groups: HashMap<String, Entries> = groups
            .into_iter()
            .map(|(name, routes)| {
                let templates = routes
                    .iter()
                    .map(|route| Template::compile(route))
                    .collect();
                (
                    name,
                    Entries {
                        routes: routes.into(),
                        templates,
                    },
                )
            })
            .collect();
        let missing = RouteGroup::VARIANTS
            .iter()
            .copied()
            .find(|group| !groups.contains_key(<&str>::from(*group)));
        match missing {
            Some(group) => Err(MissingRouteGroup { group }),
            None => Ok(Self(Arc::new(groups))),
        }
    }

    pub(super) fn entries(&self, group: RouteGroup) -> Option<&Entries> {
        self.0.get(<&str>::from(group))
    }

    /// `LiteLLMRoutes.<group>.value`
    pub fn routes(&self, group: RouteGroup) -> &[String] {
        self.entries(group)
            .map(|entries| &*entries.routes)
            .unwrap_or_default()
    }

    /// `route in LiteLLMRoutes.<group>.value`: the route is one of the group's entries as written.
    pub fn lists(&self, route: &str, group: RouteGroup) -> bool {
        self.routes(group).iter().any(|entry| entry == route)
    }

    /// The route matches one of the group's entries read as starlette templates.
    pub fn matches(&self, route: &str, group: RouteGroup) -> bool {
        self.entries(group)
            .is_some_and(|entries| entries.matches(route))
    }

    /// `_allowed_routes_check` over an operator's list: each entry is a `LiteLLMRoutes` group name
    /// whose templates match as starlette `compile_path` compiles them,
    /// an exact route, or a prefix ending in `*`. A group never grants a fine-tuning job read by
    /// the provider's own id, which the proxy would fetch with its own credentials.
    pub fn is_route_allowed<S: AsRef<str>>(&self, route: &str, allowed_routes: &[S]) -> bool {
        let group_grants = !is_raw_provider_fine_tuning_job_route(route);
        allowed_routes
            .iter()
            .any(|allowed| match self.0.get(allowed.as_ref()) {
                Some(entries) => group_grants && entries.matches_compiled(route),
                None => grants_route(route, allowed.as_ref()),
            })
    }

    /// [`Self::is_route_allowed`] with every route a group lists, read by provider id or not.
    fn lists_route<S: AsRef<str>>(&self, route: &str, allowed_routes: &[S]) -> bool {
        allowed_routes
            .iter()
            .any(|allowed| match self.0.get(allowed.as_ref()) {
                Some(entries) => entries.matches_compiled(route),
                None => grants_route(route, allowed.as_ref()),
            })
    }

    pub fn allowlist<'a>(&'a self, entries: &'a [String]) -> RouteAllowlist<'a> {
        RouteAllowlist {
            entries,
            groups: self,
        }
    }

    /// `get_actual_routes`: group names expanded to their routes, anything else kept as given.
    pub fn actual_routes<S: AsRef<str>>(&self, allowed_routes: &[S]) -> Vec<String> {
        allowed_routes
            .iter()
            .flat_map(|allowed| match self.0.get(allowed.as_ref()) {
                Some(entries) => entries.routes.to_vec(),
                None => vec![allowed.as_ref().to_owned()],
            })
            .collect()
    }
}

/// `route_matches_wildcard_pattern` over `grants_reaching_route`: an exact route or a prefix ending
/// in `*`, never a grant that only shares a Gemini v1 action's prefix.
pub(crate) fn grants_route(route: &str, allowed: &str) -> bool {
    (!is_gemini_v1_action(route) || reaches_gemini_v1_action(route, allowed))
        && matches_wildcard(route, allowed)
}

/// `RouteChecks.is_raw_provider_fine_tuning_job_route`: a read of one fine-tuning job whose id is
/// not one the proxy issued, which is base64 of UTF-8 text starting with [`MANAGED_ID_PREFIX`].
pub fn is_raw_provider_fine_tuning_job_route(route: &str) -> bool {
    if !FINE_TUNING_JOB_ROUTES.matches(route) {
        return false;
    }
    let id = route.rsplit('/').next().unwrap_or_default();
    !URL_SAFE_NO_PAD
        .decode(id.trim_end_matches('='))
        .ok()
        .and_then(|decoded| String::from_utf8(decoded).ok())
        .is_some_and(|decoded| decoded.starts_with(MANAGED_ID_PREFIX))
}

/// `public_routes_reaching_route`: [`grants_route`], and a `public_routes` entry narrower than `/*`
/// (`/models*`, `/models/*`, `/model*`) never makes unversioned Gemini inference keyless.
pub(crate) fn grants_public_route(route: &str, public_route: &str) -> bool {
    (!is_gemini_action(route, UNVERSIONED_MODELS_ROUTE)
        || reaches_gemini_action(route, public_route, UNVERSIONED_MODELS_ROUTE, ROOT))
        && grants_route(route, public_route)
}

/// `route_matches_wildcard_pattern`: a trailing `*` matches by prefix, anything else exactly.
pub fn matches_wildcard(route: &str, pattern: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => route.starts_with(prefix),
        None => route == pattern,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::test_support::{route_groups, route_table};

    #[rstest]
    #[case::exact("/scim/v2", "/scim/v2", true)]
    #[case::wildcard_child("/scim/v2/Users/1", "/scim/v2/*", true)]
    #[case::wildcard_other("/chat/completions", "/scim/v2/*", false)]
    #[case::no_wildcard_child("/scim/v2/Users", "/scim/v2", false)]
    fn wildcard(#[case] route: &str, #[case] pattern: &str, #[case] expected: bool) {
        assert_eq!(matches_wildcard(route, pattern), expected);
    }

    #[rstest]
    #[case::group("info_routes", "/key/info", true)]
    #[case::group_template("openai_routes", "/engines/gpt/chat/completions", true)]
    #[case::exact_route("/v1/messages", "/v1/messages", true)]
    #[case::wildcard_prefix("/scim/v2/*", "/scim/v2/Users/1", true)]
    #[case::wildcard_other("/scim/v2/*", "/scim/v3", false)]
    #[case::unknown_name_is_exact("not_a_group", "/not_a_group", false)]
    #[case::path_swallows_a_colon_like_compile_path(
        "google_routes",
        "/v1beta/models/a:b:generateContent",
        true
    )]
    #[case::path_may_be_empty_like_compile_path(
        "google_routes",
        "/v1beta/models/:generateContent",
        true
    )]
    #[case::path_stops_at_a_newline_like_compile_path(
        "google_routes",
        "/v1beta/models/a\nb:generateContent",
        false
    )]
    #[case::gemini_v1_template(
        "google_routes",
        "/v1/models/gemini-2.5-flash:generateContent",
        true
    )]
    #[case::gemini_v1_exact(
        "/v1/models/gemini-2.5-flash:generateContent",
        "/v1/models/gemini-2.5-flash:generateContent",
        true
    )]
    #[case::model_id_template_is_not_gemini_v1(
        "internal_user_routes",
        "/v1/models/gemini-2.5-flash:generateContent",
        false
    )]
    #[case::model_id_template_still_retrieves("internal_user_routes", "/v1/models/gpt-4o", true)]
    #[case::model_list_wildcard_is_not_gemini_v1(
        "/v1/models*",
        "/v1/models/gemini-2.5-flash:countTokens",
        false
    )]
    #[case::model_list_wildcard_is_not_gemini_v1_before_a_final_newline(
        "/v1/models*",
        "/v1/models/gemini-2.5-flash:generateContent\n",
        false
    )]
    #[case::model_id_template_is_not_gemini_v1_before_a_final_newline(
        "internal_user_routes",
        "/v1/models/gemini-2.5-flash:generateContent\n",
        false
    )]
    #[case::gemini_v1_template_before_a_final_newline(
        "google_routes",
        "/v1/models/gemini-2.5-flash:generateContent\n",
        true
    )]
    #[case::model_wildcard_is_not_gemini_v1(
        "/v1/models/gemini-2.5-flash*",
        "/v1/models/gemini-2.5-flash:generateContent",
        false
    )]
    #[case::model_list_wildcard_still_retrieves("/v1/models*", "/v1/models/gpt-4o", true)]
    #[case::shorter_model_wildcard_is_not_gemini_v1(
        "/v1/model*",
        "/v1/models/gemini-2.5-flash:generateContent",
        false
    )]
    #[case::shortest_model_wildcard_is_not_gemini_v1(
        "/v1/m*",
        "/v1/models/gemini-2.5-flash:streamGenerateContent",
        false
    )]
    #[case::shorter_model_wildcard_still_retrieves("/v1/model*", "/v1/models/gpt-4o", true)]
    #[case::v1_prefix_wildcard_reaches_gemini_v1(
        "/v1*",
        "/v1/models/gemini-2.5-flash:generateContent",
        true
    )]
    #[case::v1_wildcard_reaches_gemini_v1(
        "/v1/*",
        "/v1/models/gemini-2.5-flash:streamGenerateContent",
        true
    )]
    fn allowed_routes(#[case] allowed: &str, #[case] route: &str, #[case] expected: bool) {
        assert_eq!(route_groups().is_route_allowed(route, &[allowed]), expected);
    }

    #[rstest]
    #[case::raw_id("openai_routes", "/v1/fine_tuning/jobs/ftjob-abc123", false)]
    #[case::raw_id_unversioned("openai_routes", "/fine_tuning/jobs/ftjob-abc123", false)]
    #[case::managed_id(
        "openai_routes",
        "/v1/fine_tuning/jobs/bGl0ZWxsbV9wcm94eTtqb2I7MQ",
        true
    )]
    #[case::padded_managed_id(
        "openai_routes",
        "/v1/fine_tuning/jobs/bGl0ZWxsbV9wcm94eTtqb2I7MQ==",
        true
    )]
    #[case::base64_of_other_text("openai_routes", "/v1/fine_tuning/jobs/b3RoZXI", false)]
    #[case::managed_prefix_then_invalid_utf8(
        "openai_routes",
        "/v1/fine_tuning/jobs/bGl0ZWxsbV9wcm94eTtqb2I7__4",
        false
    )]
    #[case::list("openai_routes", "/v1/fine_tuning/jobs", true)]
    #[case::cancel("openai_routes", "/v1/fine_tuning/jobs/ftjob-abc123/cancel", true)]
    #[case::raw_id_named_exactly(
        "/v1/fine_tuning/jobs/ftjob-abc123",
        "/v1/fine_tuning/jobs/ftjob-abc123",
        true
    )]
    #[case::raw_id_under_a_wildcard("/v1/fine_tuning/*", "/v1/fine_tuning/jobs/ftjob-abc123", true)]
    fn groups_never_grant_a_fine_tuning_job_by_provider_id(
        #[case] allowed: &str,
        #[case] route: &str,
        #[case] expected: bool,
    ) {
        assert_eq!(route_groups().is_route_allowed(route, &[allowed]), expected);
    }

    #[rstest]
    #[case::raw_id("openai_routes", "/v1/fine_tuning/jobs/ftjob-abc123", true)]
    #[case::managed_id(
        "openai_routes",
        "/v1/fine_tuning/jobs/bGl0ZWxsbV9wcm94eTtqb2I7MQ",
        true
    )]
    #[case::route_outside_the_group("openai_routes", "/key/generate", false)]
    #[case::raw_id_under_a_wildcard("/v1/fine_tuning/*", "/v1/fine_tuning/jobs/ftjob-abc123", true)]
    fn a_group_lists_a_fine_tuning_job_by_provider_id_for_team_selection(
        #[case] allowed: &str,
        #[case] route: &str,
        #[case] expected: bool,
    ) {
        let entries = [allowed.to_owned()];
        assert_eq!(
            route_groups().allowlist(&entries).lists_for_team(route),
            expected
        );
    }

    #[test]
    fn a_table_without_a_group_the_core_reads_is_refused() {
        let table = route_table()
            .into_iter()
            .filter(|(name, _)| name != "public_routes");
        assert_eq!(
            RouteGroups::new(table).unwrap_err(),
            MissingRouteGroup {
                group: RouteGroup::Public
            }
        );
    }

    #[test]
    fn actual_routes_expand_groups_in_order() {
        assert_eq!(
            route_groups().actual_routes(&["/first", "master_key_only_routes", "/last"]),
            [
                "/first",
                "/global/spend/reset",
                "/memory-usage-in-mem-cache",
                "/memory-usage-in-mem-cache-items",
                "/last",
            ]
        );
    }
}

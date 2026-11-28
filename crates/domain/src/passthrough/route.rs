//! Route registration and matching (design §8.18.9 "匹配优先级").

use std::collections::BTreeSet;

/// The methods an endpoint may name (the `passthrough_endpoints.methods` allow-list).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Delete,
    Patch,
    Head,
    Options,
}

persisted_names!(HttpMethod, name, {
    Get => "GET",
    Post => "POST",
    Put => "PUT",
    Delete => "DELETE",
    Patch => "PATCH",
    Head => "HEAD",
    Options => "OPTIONS",
});

impl HttpMethod {
    /// What an endpoint that names no methods serves.
    pub const DEFAULT: [HttpMethod; 5] = [
        HttpMethod::Get,
        HttpMethod::Post,
        HttpMethod::Put,
        HttpMethod::Delete,
        HttpMethod::Patch,
    ];
}

/// Why a path or a suffix is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RouteError {
    #[error("a route path starts with `/`, is not the root, and has no empty or dot segment")]
    Path,
    #[error("a route path holds only visible ASCII without `?`, `#`, `\\`, `%` or `{{`")]
    Characters,
    #[error("a route names at least one method")]
    NoMethod,
    #[error("the path suffix is not a plain path below the target")]
    Suffix,
}

/// One route of the table: a built-in provider route or an endpoint from the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassthroughRoute {
    pub path: String,
    pub methods: BTreeSet<HttpMethod>,
    /// Matches `{path}` and `{path}/**`; otherwise only `{path}`.
    pub include_subpath: bool,
    pub builtin: bool,
}

impl PassthroughRoute {
    /// A route of the registry. An empty `methods` list is the default set.
    pub fn configured(
        path: &str,
        methods: &[HttpMethod],
        include_subpath: bool,
    ) -> Result<PassthroughRoute, RouteError> {
        PassthroughRoute::new(path, methods, include_subpath, false)
    }

    /// A route the gateway itself serves; a wildcard one is the prefix of a provider's routes.
    pub fn builtin(
        path: &str,
        methods: &[HttpMethod],
        include_subpath: bool,
    ) -> Result<PassthroughRoute, RouteError> {
        PassthroughRoute::new(path, methods, include_subpath, true)
    }

    fn new(
        path: &str,
        methods: &[HttpMethod],
        include_subpath: bool,
        builtin: bool,
    ) -> Result<PassthroughRoute, RouteError> {
        check_path(path)?;
        let methods: BTreeSet<HttpMethod> = if methods.is_empty() {
            HttpMethod::DEFAULT.into_iter().collect()
        } else {
            methods.iter().copied().collect()
        };
        Ok(PassthroughRoute {
            path: path.to_owned(),
            methods,
            include_subpath,
            builtin,
        })
    }

    pub fn matches(&self, method: HttpMethod, path: &str) -> bool {
        self.methods.contains(&method) && self.reaches(path)
    }

    fn reaches(&self, path: &str) -> bool {
        match path.strip_prefix(self.path.as_str()) {
            Some("") => true,
            Some(rest) => self.include_subpath && rest.starts_with('/'),
            None => false,
        }
    }

    fn overlaps(&self, other: &PassthroughRoute) -> bool {
        self.methods.iter().any(|m| other.methods.contains(m))
    }

    fn segments(&self) -> usize {
        self.path.split('/').filter(|s| !s.is_empty()).count()
    }

    fn rank(&self) -> (usize, bool) {
        (self.segments(), !self.include_subpath)
    }
}

fn check_path(path: &str) -> Result<(), RouteError> {
    if !path
        .bytes()
        .all(|b| b.is_ascii_graphic() && !b"?#\\%{}".contains(&b))
    {
        return Err(RouteError::Characters);
    }
    let rest = path.strip_prefix('/').ok_or(RouteError::Path)?;
    if rest.is_empty() || rest.split('/').any(|s| matches!(s, "" | "." | "..")) {
        return Err(RouteError::Path);
    }
    Ok(())
}

/// What the table makes of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// A route the gateway serves itself; the passthrough steps aside.
    Builtin,
    /// The registry route at this index of the table.
    Configured(usize),
    None,
}

/// A registry route that cannot take effect as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteWarning {
    /// A built-in route holds the same path for an overlapping method; the entry is ignored.
    ShadowedByBuiltin { index: usize, path: String },
}

fn shadowed(routes: &[PassthroughRoute], configured: &PassthroughRoute) -> bool {
    routes
        .iter()
        .any(|b| b.builtin && b.path == configured.path && b.overlaps(configured))
}

/// The registry entries that cannot take effect. Startup and every hot update report them.
pub fn warnings(routes: &[PassthroughRoute]) -> Vec<RouteWarning> {
    routes
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.builtin && shadowed(routes, r))
        .map(|(index, r)| RouteWarning::ShadowedByBuiltin {
            index,
            path: r.path.clone(),
        })
        .collect()
}

/// The most specific built-in route that serves `method` `path`.
pub fn builtin_winner<'a>(
    routes: &'a [PassthroughRoute],
    method: HttpMethod,
    path: &str,
) -> Option<&'a PassthroughRoute> {
    routes
        .iter()
        .filter(|r| r.builtin && r.matches(method, path))
        .max_by_key(|r| r.rank())
}

/// The route that serves `method` `path`. A built-in route holding the same path for an
/// overlapping method beats the registry entry. A registry entry inside a built-in wildcard
/// prefix beats that wildcard unless `builtin_first`. Otherwise the more specific route wins, and
/// of equal registry routes the earlier one.
pub fn resolve(
    routes: &[PassthroughRoute],
    method: HttpMethod,
    path: &str,
    builtin_first: bool,
) -> Resolution {
    let builtin = builtin_winner(routes, method, path);
    let configured = routes
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.builtin && r.matches(method, path) && !shadowed(routes, r))
        .fold(
            None::<(usize, &PassthroughRoute)>,
            |best, (i, r)| match best {
                Some((_, held)) if held.rank() >= r.rank() => best,
                _ => Some((i, r)),
            },
        );
    match (builtin, configured) {
        (None, None) => Resolution::None,
        (Some(_), None) => Resolution::Builtin,
        (None, Some((i, _))) => Resolution::Configured(i),
        (Some(b), Some((i, c))) => {
            if !builtin_first && b.include_subpath && b.reaches(&c.path) {
                Resolution::Configured(i)
            } else {
                Resolution::Builtin
            }
        }
    }
}

/// The table after a hot update: the built-in routes and exactly the routes of the registry as
/// it stands. A route the registry no longer holds is gone.
pub fn with_registry(
    builtin: &[PassthroughRoute],
    registry: &[PassthroughRoute],
) -> Vec<PassthroughRoute> {
    builtin.iter().chain(registry).cloned().collect()
}

/// The part of `path` below the route `base`: empty for the route itself, else `/…`. The result
/// is a plain path: no empty, dot or encoded dot segment, no backslash, no control character,
/// so appending it to the target can never leave the target's own path.
pub fn suffix_of<'a>(route: &PassthroughRoute, path: &'a str) -> Result<&'a str, RouteError> {
    let suffix = path
        .strip_prefix(route.path.as_str())
        .ok_or(RouteError::Suffix)?;
    if suffix.is_empty() {
        return Ok(suffix);
    }
    if !route.include_subpath || !safe_suffix(suffix) {
        return Err(RouteError::Suffix);
    }
    Ok(suffix)
}

fn safe_suffix(suffix: &str) -> bool {
    let Some(rest) = suffix.strip_prefix('/') else {
        return false;
    };
    let mut segments = rest.split('/');
    let last = segments.next_back().unwrap_or_default();
    suffix
        .bytes()
        .all(|b| b.is_ascii_graphic() && !b"\\?#".contains(&b))
        && segments.all(plain_segment)
        && (last.is_empty() || plain_segment(last))
}

fn plain_segment(segment: &str) -> bool {
    let lower = segment.to_ascii_lowercase();
    let decoded = lower.replace("%2e", ".");
    !matches!(decoded.as_str(), "" | "." | "..") && !lower.contains("%2f") && !lower.contains("%00")
}

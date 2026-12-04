//! Tag routing (§8.24.8, step ④ of §8.3; `litellm/router_strategy/tag_based_routing.py`): the
//! pure function that narrows the deployments of a group by the tags of the request.
//!
//! A request tag is `!tag` (the deployment must not carry it), `&tag` (it must carry it) or a
//! plain `tag` (positive match). Tags inherited from the key, team and project are plain tags the
//! caller cannot leave out. Whether a tag may be named at all is decided at admission
//! (`admission::tags::check_request_tags`); this module only filters.

use regex::Regex;

/// The tag of the deployments that serve requests no other tag matched.
pub const DEFAULT_TAG: &str = "default";

/// What tag routing needs to know about one deployment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TagFacts {
    pub tags: Vec<String>,
    /// The deployment switches tag filtering on for its whole group.
    pub enable_tag_filtering: bool,
    /// Patterns matched against `"User-Agent: <ua>"` when no tag matched.
    pub tag_regex: Vec<String>,
    /// A request that matches nothing may reach the group's deployments anyway.
    pub allow_fail_open: bool,
}

/// The tag side of one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TagRequest {
    /// The tags as the client wrote them, `!` and `&` prefixes included.
    pub requested: Vec<String>,
    /// The trusted `default_tags` of the key, team and project.
    pub inherited: Vec<String>,
    /// `enable_tag_filtering` of the request; `Some(false)` never switches filtering off.
    pub enable_tag_filtering: Option<bool>,
    pub user_agent: Option<String>,
}

/// The router-level settings of tag routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagCfg {
    pub router_enabled: bool,
    /// `true`: any common tag matches. `false` (strict): every requested tag must be carried.
    pub match_any: bool,
    /// When set, only requested tags that start with it (and the inherited tags) take part.
    pub prefix: Option<String>,
}

impl Default for TagCfg {
    fn default() -> TagCfg {
        TagCfg {
            router_enabled: false,
            match_any: true,
            prefix: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TagError {
    #[error("no deployment matches the tags of the request")]
    NoDeploymentsWithTagRouting,
}

/// The tags of the request split by their prefix symbol.
#[derive(Debug, Default)]
struct Wanted {
    exclude: Vec<String>,
    require: Vec<String>,
    positive: Vec<String>,
}

impl Wanted {
    fn is_empty(&self) -> bool {
        self.exclude.is_empty() && self.require.is_empty() && self.positive.is_empty()
    }
}

/// The tag name of a requested tag, without its `!` or `&` symbol.
fn bare(tag: &str) -> &str {
    tag.strip_prefix(['!', '&']).unwrap_or(tag)
}

fn wanted(req: &TagRequest, cfg: &TagCfg) -> Wanted {
    let mut out = Wanted::default();
    let participates = |tag: &str| {
        cfg.prefix
            .as_deref()
            .is_none_or(|prefix| bare(tag).starts_with(prefix))
    };
    for tag in req.requested.iter().filter(|tag| participates(tag)) {
        let target = if tag.starts_with('!') {
            &mut out.exclude
        } else if tag.starts_with('&') {
            &mut out.require
        } else {
            &mut out.positive
        };
        let name = bare(tag).to_owned();
        if !target.contains(&name) {
            target.push(name);
        }
    }
    for tag in &req.inherited {
        if !out.positive.contains(tag) {
            out.positive.push(tag.clone());
        }
    }
    out
}

fn carries(facts: &TagFacts, tag: &str) -> bool {
    facts.tags.iter().any(|own| own == tag)
}

fn positive_match(facts: &TagFacts, positive: &[String], match_any: bool) -> bool {
    if positive.is_empty() {
        return true;
    }
    if match_any {
        positive.iter().any(|tag| carries(facts, tag))
    } else {
        positive.iter().all(|tag| carries(facts, tag))
    }
}

fn regex_match(facts: &TagFacts, user_agent: Option<&str>, strict: bool) -> bool {
    let Some(user_agent) = user_agent else {
        return false;
    };
    if strict && !facts.tags.is_empty() {
        return false;
    }
    let subject = format!("User-Agent: {user_agent}");
    facts
        .tag_regex
        .iter()
        .filter_map(|pattern| Regex::new(pattern).ok())
        .any(|pattern| pattern.is_match(&subject))
}

/// The indices of `cands` the request may use, in order.
///
/// Filtering applies when the request, the router or any deployment of the group asks for it
/// (a `false` in the request cannot turn it off). A request that matches nothing falls back to
/// the `default` deployments, then, only if some deployment allows it, to the whole group bound
/// by the inherited tags alone, otherwise it is refused.
pub fn select(cands: &[TagFacts], req: &TagRequest, cfg: &TagCfg) -> Result<Vec<usize>, TagError> {
    let enabled = req.enable_tag_filtering == Some(true)
        || cfg.router_enabled
        || cands.iter().any(|c| c.enable_tag_filtering);
    let pick = |keep: &dyn Fn(&TagFacts) -> bool| -> Vec<usize> {
        cands
            .iter()
            .enumerate()
            .filter(|(_, facts)| keep(facts))
            .map(|(index, _)| index)
            .collect()
    };
    if !enabled {
        return Ok(pick(&|_| true));
    }
    let wanted = wanted(req, cfg);
    let defaults = |facts: &TagFacts| carries(facts, DEFAULT_TAG);
    if wanted.is_empty() {
        let pool = pick(&defaults);
        return Ok(if pool.is_empty() {
            pick(&|_| true)
        } else {
            pool
        });
    }
    let allowed = |facts: &TagFacts| !wanted.exclude.iter().any(|tag| carries(facts, tag));
    let required = |facts: &TagFacts| wanted.require.iter().all(|tag| carries(facts, tag));
    let strict = !cfg.match_any;
    let matched = pick(&|facts| {
        allowed(facts)
            && required(facts)
            && (positive_match(facts, &wanted.positive, cfg.match_any)
                || regex_match(facts, req.user_agent.as_deref(), strict))
    });
    if !matched.is_empty() {
        return Ok(matched);
    }
    let fallback = pick(&|facts| defaults(facts) && allowed(facts));
    if !fallback.is_empty() {
        return Ok(fallback);
    }
    if cands.iter().any(|c| c.allow_fail_open) {
        let pool = pick(&|facts| positive_match(facts, &req.inherited, cfg.match_any));
        if !pool.is_empty() {
            return Ok(pool);
        }
    }
    Err(TagError::NoDeploymentsWithTagRouting)
}

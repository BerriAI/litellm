//! The registry lookups the host serves as `registry()` queries, answered over the deployments and
//! the host indexes ([`crate::host_index::HostIndexes`]) the way the Python router answers them.
//!
//! A lookup answers with [`Row`]s: positions in the deployment list (each with how the row renames
//! the deployment), wildcard routes, or a position the Python list could not be read at. The host
//! turns a position into the entry object it stores, so identity and in-place reads stay its own;
//! a [`Row::Raw`] is handed back for the host to index its list by, which raises exactly where the
//! Python router's own read raised (an index a caller wrote junk into).

use std::sync::Arc;

use jiff::Timestamp;
use litellm_python_compat::truthy::json_truthy as truthy;
use serde_json::{Map, Value, json};

use litellm_router_types::{ModelEntry, SpecialModel};

use crate::{
    host_index::{HostIndexes, id_text, pattern_to_regex, regex_match},
    registry::{Deployment, Registry},
};

/// One row of a lookup's answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Row {
    /// The deployment at `position`, under `name` when the row renames it (an alias or a routing
    /// group), as a routing group's member `member` of `group` when `group` is set (its row drops
    /// the member's `access_groups` and takes the group's priority as its `order`).
    At {
        position: usize,
        name: Option<String>,
        group: Option<(String, String)>,
    },
    /// A wildcard route: a copy of a pattern router's deployment, under `name`.
    Pattern { entry: Value, name: String },
    /// A position the list cannot be read at: the host indexes its list by it, and raises.
    Raw(Value),
    /// A position container that is not a list: the host iterates it as its list's positions.
    RawPositions(Value),
}

impl Row {
    /// The row as the host reads it.
    pub fn wire(&self) -> Value {
        match self {
            Self::At {
                position,
                name,
                group,
            } => {
                let mut row = Map::new();
                row.insert("at".to_owned(), json!(position));
                if let Some(name) = name {
                    row.insert("name".to_owned(), json!(name));
                }
                if let Some((group, member)) = group {
                    row.insert("group".to_owned(), json!(group));
                    row.insert("member".to_owned(), json!(member));
                }
                Value::Object(row)
            }
            Self::Pattern { entry, name } => json!({"pattern": entry, "name": name}),
            Self::Raw(value) => json!({"raw": value}),
            Self::RawPositions(value) => json!({"raw_positions": value}),
        }
    }
}

/// An alias `model_list` lists: its name and the group it targets (`hidden` aliases already left
/// out by the host when the whole list is asked for).
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct AliasItem {
    pub alias: String,
    pub target: String,
}

/// A routing group callable by its name (the host leaves out one a deployment or an alias
/// shadows): its name and member model groups.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct CallableGroup {
    pub name: String,
    pub members: Vec<String>,
}

/// What `get_model_list` composes beyond the deployments: the aliases and callable routing groups
/// it lists, and the wildcard requests a name no deployment serves is routed by.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(default)]
pub struct ListScope {
    pub aliases: Vec<AliasItem>,
    pub groups: Vec<CallableGroup>,
    /// `get_deployments_by_pattern`'s requests: the name, then the name under its provider.
    pub wildcard: Vec<String>,
    /// Only one part of the list: `"aliases"` (`_core_get_model_list_from_model_alias`) or
    /// `"groups"` (`_core_get_model_list_from_routing_groups`).
    pub only: Option<String>,
}

/// A row read for a lookup's filters: the deployment's fields as the row shows them.
struct View<'a> {
    name: &'a str,
    info: &'a Map<String, Value>,
    params: &'a Map<String, Value>,
    strips_access_groups: bool,
}

/// The lookups over one registry version.
pub struct Lookup<'a> {
    registry: &'a Registry,
    deployments: &'a [Arc<Deployment>],
    host: &'a HostIndexes,
}

impl<'a> Lookup<'a> {
    pub fn new(registry: &'a Registry) -> Self {
        Self {
            registry,
            deployments: registry.deployments_from(0),
            host: registry.host_indexes(),
        }
    }

    /// `list[value]` as Python reads it: an int (or bool) in range, negative from the end.
    fn position(&self, value: &Value) -> Option<usize> {
        let len = i64::try_from(self.deployments.len()).ok()?;
        let index = match value {
            Value::Bool(flag) => i64::from(*flag),
            Value::Number(number) => number.as_i64()?,
            _ => return None,
        };
        let index = if index < 0 { len + index } else { index };
        (0..len)
            .contains(&index)
            .then(|| usize::try_from(index).ok())
            .flatten()
    }

    /// Every position `held` (what an index holds) names, read before any is filtered, as the
    /// Python router reads them into a tuple first: `Err` with the row that raises.
    fn positions(&self, held: &Value) -> Result<Vec<usize>, Row> {
        let items = match held {
            Value::Array(items) => items,
            // Iterating an empty string or dict reads no position; anything else raises.
            Value::String(text) if text.is_empty() => return Ok(Vec::new()),
            Value::Object(map) if map.is_empty() => return Ok(Vec::new()),
            _ => return Err(Row::RawPositions(held.clone())),
        };
        items
            .iter()
            .map(|item| self.position(item).ok_or_else(|| Row::Raw(item.clone())))
            .collect()
    }

    fn view(&self, position: usize) -> View<'a> {
        let deployment = &self.deployments[position];
        View {
            name: &deployment.model_name,
            info: &deployment.model_info.raw,
            params: &deployment.raw_params,
            strips_access_groups: false,
        }
    }

    fn row_view<'r>(&self, row: &'r Row) -> Option<View<'r>>
    where
        'a: 'r,
    {
        match row {
            Row::At {
                position,
                name,
                group,
            } => {
                let base = self.view(*position);
                Some(View {
                    name: name.as_deref().unwrap_or(base.name),
                    strips_access_groups: group.is_some(),
                    ..base
                })
            }
            Row::Pattern { entry, name } => Some(View {
                name,
                info: entry
                    .get("model_info")
                    .and_then(Value::as_object)
                    .unwrap_or(empty()),
                params: entry
                    .get("litellm_params")
                    .and_then(Value::as_object)
                    .unwrap_or(empty()),
                strips_access_groups: false,
            }),
            Row::Raw(_) | Row::RawPositions(_) => None,
        }
    }

    // -- deployments by name -------------------------------------------------------------------

    /// `_core_get_all_deployments`: the team's deployments under public name `model_name`, else
    /// the group's, else (for a team) every deployment the name includes; each under `rename`.
    pub fn all(&self, model_name: &str, team_id: Option<&str>, rename: Option<&str>) -> Vec<Row> {
        let rows = |positions: Vec<usize>| -> Vec<Row> {
            positions
                .into_iter()
                .filter(|position| should_include(model_name, &self.view(*position), team_id))
                .map(|position| Row::At {
                    position,
                    name: rename.map(str::to_owned),
                    group: None,
                })
                .collect()
        };
        if let Some(team) = team_id
            && let Some(held) = self.host.team_named(team, model_name)
        {
            match self.positions(held) {
                Ok(positions) => {
                    let found = rows(positions);
                    if !found.is_empty() {
                        return found;
                    }
                }
                Err(raw) => return vec![raw],
            }
        }
        if let Some(held) = self.host.name_entry(model_name) {
            return match self.positions(held) {
                Ok(positions) => rows(positions),
                Err(raw) => vec![raw],
            };
        }
        if team_id.is_some() {
            return rows((0..self.deployments.len()).collect());
        }
        Vec::new()
    }

    /// `_team_deployments_across_teams`: every team's deployments under public name `model`, and
    /// how many distinct teams own them.
    pub fn across_teams(&self, model: &str) -> (Vec<Row>, usize) {
        let mut rows = Vec::new();
        for (_, public, held) in &self.host.team_model {
            if public != model {
                continue;
            }
            match self.positions(held) {
                Ok(positions) => rows.extend(positions.into_iter().map(|position| Row::At {
                    position,
                    name: None,
                    group: None,
                })),
                Err(raw) => return (vec![raw], 0),
            }
        }
        let mut teams: Vec<&Value> = Vec::new();
        for row in &rows {
            if let Some(view) = self.row_view(row)
                && let Some(team) = view.info.get("team_id").filter(|team| !team.is_null())
                && !teams.contains(&team)
            {
                teams.push(team);
            }
        }
        let count = teams.len();
        (rows, count)
    }

    /// `_core_config_deployments`: the deployments a config declared (no `db_model: true`).
    pub fn config(&self) -> Vec<Row> {
        (0..self.deployments.len())
            .filter(|position| {
                self.view(*position).info.get("db_model") != Some(&Value::Bool(true))
            })
            .map(|position| Row::At {
                position,
                name: None,
                group: None,
            })
            .collect()
    }

    /// `_core_get_model_ids`: the ids of the group's deployments, or (no group) of the id map's
    /// entries, without team deployments when `exclude_team_models`. `Err` with the row that raises.
    pub fn model_ids(
        &self,
        model_name: Option<&str>,
        exclude_team_models: bool,
    ) -> Result<Vec<String>, Row> {
        let kept = |view: &View<'_>| {
            view.info.contains_key("id")
                && !(exclude_team_models && view.info.get("team_id").is_some_and(truthy))
        };
        if let Some(name) = model_name {
            let Some(held) = self.host.name_entry(name) else {
                return Ok(Vec::new());
            };
            return Ok(self
                .positions(held)?
                .into_iter()
                .map(|position| self.view(position))
                .filter(kept)
                .map(|view| id_text(&view.info["id"]))
                .collect());
        }
        let mut ids = Vec::new();
        for (id, held) in &self.host.id_map {
            let position = self.position(held).ok_or_else(|| Row::Raw(held.clone()))?;
            if kept(&self.view(position)) {
                ids.push(id.clone());
            }
        }
        Ok(ids)
    }

    // -- the model list --------------------------------------------------------------------------

    /// `_core_get_model_list`: the name's deployments, its alias rows and routing group rows, its
    /// wildcard routes when nothing else serves it, or (no name) every alias and group row and
    /// then every deployment.
    pub fn model_list(
        &self,
        model_name: Option<&str>,
        team_id: Option<&str>,
        scope: &ListScope,
    ) -> Vec<Row> {
        let only = scope.only.as_deref();
        let mut rows = Vec::new();
        if let Some(name) = model_name
            && only.is_none()
        {
            rows.extend(self.all(name, team_id, None));
        }
        let aliases: &[AliasItem] = if only == Some("groups") {
            &[]
        } else {
            &scope.aliases
        };
        for alias in aliases {
            match scope.groups.iter().find(|group| group.name == alias.target) {
                Some(group) => {
                    rows.extend(self.group_rows(group).into_iter().map(|row| match row {
                        Row::At {
                            position, group, ..
                        } => Row::At {
                            position,
                            name: Some(alias.alias.clone()),
                            group,
                        },
                        other => other,
                    }))
                }
                None => rows.extend(self.all(&alias.target, None, Some(&alias.alias))),
            }
        }
        match (model_name, only) {
            (_, Some("aliases")) => {}
            (Some(name), _) => {
                if let Some(group) = scope.groups.iter().find(|group| group.name == name) {
                    rows.extend(self.group_rows(group));
                }
            }
            (None, _) => {
                for group in &scope.groups {
                    rows.extend(self.group_rows(group));
                }
            }
        }
        if only.is_some() {
            return rows;
        }
        if let Some(name) = model_name
            && rows.is_empty()
        {
            rows.extend(self.wildcard(name, team_id, &scope.wildcard));
        }
        if model_name.is_none() {
            rows.extend((0..self.deployments.len()).map(|position| Row::At {
                position,
                name: None,
                group: None,
            }));
        }
        rows
    }

    /// The whole list's rows, or the first row the host's read of the list raises at.
    fn readable(&self, rows: Vec<Row>) -> Result<Vec<Row>, Row> {
        match rows
            .iter()
            .find(|row| matches!(row, Row::Raw(_) | Row::RawPositions(_)))
        {
            Some(raw) => Err(raw.clone()),
            None => Ok(rows),
        }
    }

    /// A callable routing group's rows: each member's deployments under the group's name.
    fn group_rows(&self, group: &CallableGroup) -> Vec<Row> {
        let mut rows = Vec::new();
        for member in &group.members {
            for row in self.all(member, None, Some(&group.name)) {
                rows.push(match row {
                    Row::At { position, name, .. } => Row::At {
                        position,
                        name,
                        group: Some((group.name.clone(), member.clone())),
                    },
                    other => other,
                });
            }
        }
        rows
    }

    /// `_get_wildcard_deployments`: the global router's routes for the requests, then the team's.
    fn wildcard(&self, name: &str, team_id: Option<&str>, requests: &[String]) -> Vec<Row> {
        let route = |router: &crate::host_index::PatternRouter| -> Vec<Value> {
            requests
                .iter()
                .find_map(|request| {
                    router
                        .route(request, None)
                        .filter(|routed| !routed.is_empty())
                })
                .unwrap_or_default()
        };
        let mut routed = route(&self.host.patterns);
        if let Some(team) = team_id
            && let Some((_, router)) = self.host.team_patterns.iter().find(|(t, _)| t == team)
        {
            routed.extend(route(router));
        }
        routed
            .into_iter()
            .map(|entry| Row::Pattern {
                entry,
                name: name.to_owned(),
            })
            .collect()
    }

    pub fn has_team_wildcards(&self, team_id: &str) -> bool {
        self.host.team_patterns.iter().any(|(t, _)| t == team_id)
    }

    /// The deployments `team_id`'s own wildcard pattern routes `name` to
    /// (`_core_team_pattern_routers`, keyed by `team_public_model_name`).
    pub fn team_wildcard(&self, name: &str, team_id: &str) -> Vec<Arc<Deployment>> {
        let Some((_, router)) = self.host.team_patterns.iter().find(|(t, _)| t == team_id) else {
            return Vec::new();
        };
        router
            .route(name, None)
            .unwrap_or_default()
            .iter()
            .filter_map(|entry| entry.get("model_info")?.get("id").map(id_text))
            .filter_map(|id| self.deployments.iter().find(|d| d.id == id).cloned())
            .collect()
    }

    /// `_core_get_model_names`: per row of the whole list, a team deployment's public name for
    /// its own team, else the row's name.
    pub fn model_names(
        &self,
        team_id: Option<&str>,
        scope: &ListScope,
    ) -> Result<Vec<String>, Row> {
        let rows = self.readable(self.model_list(None, None, scope))?;
        let mut names = Vec::new();
        for row in &rows {
            let Some(view) = self.row_view(row) else {
                continue;
            };
            match view.info.get("team_id").filter(|team| truthy(team)) {
                Some(team) => {
                    if team_id.is_some_and(|id| team == &Value::String(id.to_owned()))
                        && let Some(public) = view
                            .info
                            .get("team_public_model_name")
                            .filter(|public| truthy(public))
                    {
                        names.push(id_text(public));
                    }
                }
                None => names.push(view.name.to_owned()),
            }
        }
        Ok(names)
    }

    /// `_core_get_model_access_groups`: access group to the names of the rows that declare it,
    /// in the order they appear.
    pub fn access_groups(
        &self,
        model_name: Option<&str>,
        access_group: Option<&str>,
        team_id: Option<&str>,
        scope: &ListScope,
    ) -> Result<Vec<(String, Vec<String>)>, Row> {
        let mut groups: Vec<(String, Vec<String>)> = Vec::new();
        for row in self.readable(self.model_list(model_name, team_id, scope))? {
            let Some(view) = self.row_view(&row) else {
                continue;
            };
            if view.info.is_empty() || view.strips_access_groups {
                continue;
            }
            // `access_groups or []`, iterated: a list's items, a string's characters.
            let declared: Vec<String> = match view.info.get("access_groups") {
                Some(Value::Array(items)) => items.iter().map(id_text).collect(),
                Some(Value::String(text)) => text.chars().map(String::from).collect(),
                _ => continue,
            };
            for group in declared {
                if access_group.is_some_and(|wanted| wanted != group) {
                    continue;
                }
                match groups.iter_mut().find(|(held, _)| *held == group) {
                    Some((_, names)) => names.push(view.name.to_owned()),
                    None => groups.push((group, vec![view.name.to_owned()])),
                }
            }
        }
        Ok(groups)
    }

    /// `_core_resolve_model_name_from_model_id`'s scan of the whole list: whether it lists any
    /// row, and the name of the first row whose `litellm_params.model` is `model_id`, or ends in
    /// `/model_id` or `:model_id`.
    pub fn name_serving(
        &self,
        model_id: &str,
        scope: &ListScope,
    ) -> Result<(bool, Option<String>), Row> {
        let rows = self.readable(self.model_list(None, None, scope))?;
        let (slash, colon) = (format!("/{model_id}"), format!(":{model_id}"));
        let name = rows.iter().find_map(|row| {
            let view = self.row_view(row)?;
            let model = view.params.get("model").and_then(Value::as_str)?;
            (model == model_id || model.ends_with(&slash) || model.ends_with(&colon))
                .then_some(view.name)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        });
        Ok((!rows.is_empty(), name))
    }

    // -- teams and credentials -------------------------------------------------------------------

    /// `_core_team_model_has_alternatives`: whether the team's public name of deployment `id` has
    /// another unpaused deployment of that team.
    pub fn team_model_has_alternatives(&self, id: &str) -> Result<bool, Row> {
        let Some(held) = self.host.id_entry(id) else {
            return Ok(false);
        };
        let position = self.position(held).ok_or_else(|| Row::Raw(held.clone()))?;
        let info = self.view(position).info;
        let (Some(Value::String(team)), Some(Value::String(public))) =
            (info.get("team_id"), info.get("team_public_model_name"))
        else {
            return Ok(false);
        };
        let Some(siblings) = self.host.team_named(team, public) else {
            return Ok(false);
        };
        let unpaused = self
            .positions(siblings)?
            .into_iter()
            .filter(|position| self.view(*position).info.get("blocked") != Some(&Value::Bool(true)))
            .count();
        Ok(unpaused > 1)
    }

    /// `_get_model_group_deployment_usable_by_team`: the first deployment of the group the team
    /// may use.
    pub fn group_deployment_usable_by_team(
        &self,
        model_group: &str,
        team_id: Option<&str>,
    ) -> Result<Option<usize>, Row> {
        // `.get(name) or ()`: nothing held, or a falsy value, reads no position.
        let Some(held) = self
            .host
            .name_entry(model_group)
            .filter(|held| truthy(held))
        else {
            return Ok(None);
        };
        let Value::Array(items) = held else {
            return Err(Row::RawPositions(held.clone()));
        };
        for item in items {
            let position = self.position(item).ok_or_else(|| Row::Raw(item.clone()))?;
            if usable_by_team(&self.view(position), team_id) {
                return Ok(Some(position));
            }
        }
        Ok(None)
    }

    /// `_get_team_public_name_deployment`: the first deployment of the team's public name.
    pub fn team_public_name_deployment(
        &self,
        model_id: &str,
        team_id: &str,
    ) -> Result<Option<usize>, Row> {
        match self.host.team_named(team_id, model_id) {
            Some(Value::Array(items)) => match items.first() {
                Some(item) => self
                    .position(item)
                    .map(Some)
                    .ok_or_else(|| Row::Raw(item.clone())),
                None => Ok(None),
            },
            Some(held) if truthy(held) => Err(Row::RawPositions(held.clone())),
            Some(_) | None => Ok(None),
        }
    }

    // -- routable deployments --------------------------------------------------------------------

    /// `_routable_deployments`: the routable group's deployments for the team (those it may use
    /// when any), without paused ones.
    pub fn routable(&self, model_group: &str, team_id: Option<&str>) -> Vec<Row> {
        let named = self.all(model_group, team_id, None);
        if named
            .iter()
            .any(|row| matches!(row, Row::Raw(_) | Row::RawPositions(_)))
        {
            return named;
        }
        let usable: Vec<&Row> = named
            .iter()
            .filter(|row| {
                self.row_view(row)
                    .is_some_and(|view| usable_by_team(&view, team_id))
            })
            .collect();
        let pool: Vec<&Row> = if usable.is_empty() {
            named.iter().collect()
        } else {
            usable
        };
        pool.into_iter()
            .filter(|row| {
                self.row_view(row)
                    .is_some_and(|view| view.info.get("blocked") != Some(&Value::Bool(true)))
            })
            .cloned()
            .collect()
    }

    /// `_core_get_candidate_model_ids_for_route`'s ids of `rows`, in first-seen order.
    pub fn ids_of(&self, rows: &[Row]) -> Result<Vec<String>, Row> {
        let mut ids: Vec<String> = Vec::new();
        for row in rows {
            let view = match row {
                Row::Raw(_) | Row::RawPositions(_) => return Err(row.clone()),
                _ => self.row_view(row).expect("a readable row"),
            };
            if let Some(id) = view.info.get("id").filter(|id| !id.is_null()) {
                let id = id_text(id);
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        Ok(ids)
    }

    /// `_core_get_candidate_model_ids_for_route` once the alias resolved `resolved`: the
    /// members' ids when it names a callable routing group (`members`), else, for a name that is
    /// no model group, the team's deployments under it or its wildcard routes, else the group's.
    pub fn candidate_ids(
        &self,
        resolved: &str,
        team_id: Option<&str>,
        allowed_models: Option<&[String]>,
        members: Option<&[String]>,
        requests: &[String],
        now: Timestamp,
    ) -> Result<Vec<String>, Row> {
        if let Some(members) = members {
            let mut ids: Vec<String> = Vec::new();
            for member in members {
                for id in self.ids_of(&self.all(member, team_id, None))? {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
            return Ok(ids);
        }
        let named = Value::String(resolved.to_owned());
        if !self.host.model_names.contains(&named) {
            if team_id.is_some() {
                let team_rows = self.all(resolved, team_id, None);
                if !team_rows.is_empty() {
                    return self.ids_of(&team_rows);
                }
            }
            let wildcard = self.wildcard_route(resolved, team_id, allowed_models, requests, now);
            if !wildcard.is_empty() {
                return self.ids_of(&wildcard);
            }
        }
        self.ids_of(&self.all(resolved, team_id, None))
    }

    /// The proxy-wide wildcard deployments a team's caller may be served ahead of the team's own
    /// wildcard: the ones its allowed models (`models` plus `team_models`) still admit `model` to
    /// with the team's own wildcard public names left out. An empty list allows every model and a
    /// list not given grants nothing. A list that reaches them only through access groups is kept
    /// to the members in those groups.
    pub(crate) fn granted_ahead_of_team_wildcard(
        &self,
        team_id: &str,
        allowed_models: Option<&[String]>,
        model: &str,
        proxy_wide: Vec<Arc<Deployment>>,
    ) -> Vec<Arc<Deployment>> {
        let Some(allowed) = allowed_models else {
            return Vec::new();
        };
        if allowed.is_empty() {
            return proxy_wide;
        }
        let own = self.host.team_public_names_of(team_id);
        let granted: Vec<&str> = allowed
            .iter()
            .map(String::as_str)
            .filter(|entry| !(entry.contains('*') && own.iter().any(|name| name == entry)))
            .collect();
        let admits = |entry: &&str| match ModelEntry::of(entry) {
            ModelEntry::Special(special) => special == SpecialModel::Every,
            ModelEntry::Name(name) => name == model,
            ModelEntry::Pattern(pattern) => {
                proxy_wide.iter().any(|d| d.model_name == pattern)
                    || regex_match(&pattern_to_regex(pattern), model).is_some()
            }
        };
        if granted.iter().any(admits) {
            return proxy_wide;
        }
        let in_granted_group = |d: &Arc<Deployment>| {
            let groups = &d.model_info.access_groups;
            groups.iter().any(|group| granted.contains(&group.as_str()))
        };
        proxy_wide.into_iter().filter(in_granted_group).collect()
    }

    /// [`Self::granted_ahead_of_team_wildcard`] over deployment ids.
    pub fn granted_ids_ahead_of_team_wildcard(
        &self,
        team_id: &str,
        allowed_models: Option<&[String]>,
        model: &str,
        proxy_wide: &[String],
    ) -> Vec<String> {
        let held = self
            .deployments
            .iter()
            .filter(|d| proxy_wide.contains(&d.id));
        self.granted_ahead_of_team_wildcard(team_id, allowed_models, model, held.cloned().collect())
            .iter()
            .map(|d| d.id.clone())
            .collect()
    }

    /// `_core_wildcard_route_deployments`: the team router's routes for `model` unless the global
    /// router's hold a lower `wildcard_order` and the caller is granted them
    /// ([`Self::granted_ahead_of_team_wildcard`]). `requests` is `model` as spelled, then under its
    /// provider, which is tried only where resolution tries it ([`crate::resolve::wildcard_name`]).
    pub fn wildcard_route(
        &self,
        model: &str,
        team_id: Option<&str>,
        allowed_models: Option<&[String]>,
        requests: &[String],
        now: Timestamp,
    ) -> Vec<Row> {
        let under_provider =
            crate::resolve::wildcard_name(self.registry, model, false, team_id).is_some();
        let requests = if under_provider {
            requests
        } else {
            requests.get(..1).unwrap_or(requests)
        };
        let route = |router: &crate::host_index::PatternRouter| -> Vec<Value> {
            requests
                .iter()
                .find_map(|request| {
                    router
                        .route(request, None)
                        .filter(|routed| !routed.is_empty())
                })
                .unwrap_or_default()
        };
        let team_owned = team_id
            .and_then(|team| self.host.team_patterns.iter().find(|(t, _)| t == team))
            .map(|(_, router)| route(router))
            .unwrap_or_default();
        let proxy_wide = route(&self.host.patterns);
        let ordered = |entry: &Value| {
            entry
                .pointer("/model_info/wildcard_order")
                .is_some_and(Value::is_i64)
        };
        let eligible = |route: &[Value]| {
            let ids: std::collections::HashSet<String> = route
                .iter()
                .filter(|entry| {
                    let owner = entry.pointer("/model_info/team_id");
                    owner.is_none_or(|owner| owner.is_null() || owner.as_str() == team_id)
                })
                .filter_map(|entry| entry.pointer("/model_info/id").map(id_text))
                .collect();
            let usable = self.deployments.iter().filter(|d| ids.contains(&d.id));
            crate::access::filter_reserved(usable.cloned().collect(), team_id, now).0
        };
        let overriding = team_id
            .filter(|_| !team_owned.is_empty() && proxy_wide.iter().any(ordered))
            .map(|team| {
                let open = eligible(&proxy_wide);
                self.granted_ahead_of_team_wildcard(team, allowed_models, model, open)
            })
            .filter(|open| !crate::registry::team_wildcard_wins(&eligible(&team_owned), open));
        let routed = match overriding {
            Some(open) => proxy_wide
                .into_iter()
                .filter(|entry| {
                    let id = entry.pointer("/model_info/id").map(id_text);
                    open.iter().any(|d| Some(&d.id) == id.as_ref())
                })
                .collect(),
            None if team_owned.is_empty() => proxy_wide,
            None => team_owned,
        };
        routed
            .into_iter()
            .map(|entry| Row::Pattern {
                entry,
                name: model.to_owned(),
            })
            .collect()
    }
}

/// `_core_should_include_deployment`: the team's deployment under its public name, or a
/// deployment of the group the team may use.
fn should_include(model_name: &str, view: &View<'_>, team_id: Option<&str>) -> bool {
    let team_value = team_id.map(|team| Value::String(team.to_owned()));
    let model_team = view.info.get("team_id");
    if let Some(team) = &team_value
        && model_team == Some(team)
        && view.info.get("team_public_model_name") == Some(&Value::String(model_name.to_owned()))
    {
        return true;
    }
    if view.name == model_name {
        return team_value.is_none()
            || model_team.is_none_or(Value::is_null)
            || model_team == team_value.as_ref();
    }
    false
}

/// `deployment_usable_by_team`: a deployment no team owns, or one the team owns.
fn usable_by_team(view: &View<'_>, team_id: Option<&str>) -> bool {
    match view.info.get("team_id").filter(|team| !team.is_null()) {
        None => true,
        Some(owner) => team_id.is_some_and(|team| owner == &Value::String(team.to_owned())),
    }
}

fn empty() -> &'static Map<String, Value> {
    static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(Map::new)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::registry::DeploymentSpec;

    fn registry(entries: Value) -> Registry {
        let mut registry = Registry::default();
        for entry in entries.as_array().unwrap() {
            let spec: DeploymentSpec = serde_json::from_value(entry.clone()).unwrap();
            registry.push_built(spec, false).unwrap();
        }
        registry
    }

    #[test]
    fn a_teams_wildcard_routes_only_the_names_its_public_pattern_matches() {
        let registry = registry(json!([
            {"model_name": "t1-w", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "tw1", "team_id": "T1", "team_public_model_name": "tw-*"}},
            {"model_name": "g", "litellm_params": {"model": "openai/g"}, "model_info": {"id": "gp"}},
        ]));
        let lookup = Lookup::new(&registry);
        let ids = |name: &str, team: &str| -> Vec<String> {
            let routed = lookup.team_wildcard(name, team);
            routed.iter().map(|d| d.id.clone()).collect()
        };
        assert_eq!(ids("tw-gpt-4o", "T1"), ["tw1"]);
        assert!(ids("gpt-4o", "T1").is_empty());
        assert!(ids("tw-gpt-4o", "T2").is_empty());
    }

    #[rstest::rstest]
    #[case::narrower_proxy_wide_pattern_without_orders(
        "or/*",
        None,
        "or/google/*",
        None,
        None,
        Some("T"),
        "team"
    )]
    #[case::proxy_wide_order_alone("or/*", None, "or/google/*", Some(1), None, Some("T"), "shared")]
    #[case::team_order_alone("or/*", Some(1), "or/google/*", None, None, Some("T"), "team")]
    #[case::lower_proxy_wide_order(
        "or/*",
        Some(2),
        "or/google/*",
        Some(1),
        None,
        Some("T"),
        "shared"
    )]
    #[case::lower_team_order("or/*", Some(1), "or/google/*", Some(2), None, Some("T"), "team")]
    #[case::equal_orders("or/*", Some(1), "or/google/*", Some(1), None, Some("T"), "team")]
    #[case::large_proxy_wide_order(
        "or/*",
        None,
        "or/google/*",
        Some(i64::MAX),
        None,
        Some("T"),
        "shared"
    )]
    #[case::narrower_team_pattern_with_proxy_wide_order(
        "or/google/*",
        None,
        "or/*",
        Some(1),
        None,
        Some("T"),
        "shared"
    )]
    #[case::order_on_an_unrelated_pattern(
        "or/*",
        None,
        "or/meta/*",
        Some(1),
        None,
        Some("T"),
        "team"
    )]
    #[case::order_of_another_team(
        "or/*",
        None,
        "or/google/*",
        Some(1),
        Some("U"),
        Some("T"),
        "team"
    )]
    #[case::no_team("or/*", Some(1), "or/google/*", None, None, None, "shared")]
    #[case::another_team("or/google/*", Some(1), "or/*", None, None, Some("U"), "shared")]
    fn the_lower_wildcard_order_routes_a_team_and_its_own_wins_a_tie(
        #[case] team_pattern: &str,
        #[case] team_order: Option<i64>,
        #[case] other_pattern: &str,
        #[case] other_order: Option<i64>,
        #[case] other_owner: Option<&str>,
        #[case] team_id: Option<&str>,
        #[case] served_by: &str,
    ) {
        let registry = registry(json!([
            {"model_name": "model_name_T_1", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "team", "team_id": "T", "team_public_model_name": team_pattern,
                            "wildcard_order": team_order}},
            {"model_name": other_pattern, "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "shared", "team_id": other_owner, "wildcard_order": other_order}},
        ]));
        let model = "or/google/gemini";
        let routed = Lookup::new(&registry).wildcard_route(
            model,
            team_id,
            Some(&[]),
            &[model.to_owned()],
            Timestamp::now(),
        );
        let ids: Vec<Value> = routed
            .iter()
            .filter_map(|row| row.wire().pointer("/pattern/model_info/id").cloned())
            .collect();
        assert_eq!(ids, [json!(served_by)]);
    }

    #[rstest::rstest]
    #[case::no_list_given(json!(null), "team")]
    #[case::every_model(json!([]), "shared")]
    #[case::only_the_teams_own_wildcard(json!(["gpt-4", "or/*"]), "team")]
    #[case::only_the_team_wildcards_access_group(json!(["team-group"]), "team")]
    #[case::an_every_model_entry(json!(["or/*", "all-proxy-models"]), "shared")]
    #[case::the_requested_name(json!(["or/*", "or/google/gemini"]), "shared")]
    #[case::the_proxy_wide_pattern(json!(["or/*", "or/google/*"]), "shared")]
    #[case::another_wildcard_matching_the_name(json!(["or/*", "or/goo*"]), "shared")]
    #[case::the_proxy_wide_access_group(json!(["or/*", "restricted"]), "shared")]
    #[case::an_access_group_whose_member_ranks_after_the_team(json!(["or/*", "late"]), "team")]
    fn a_proxy_wide_wildcard_order_routes_a_team_only_when_the_caller_is_granted_it_apart_from_the_teams_wildcard(
        #[case] allowed_models: Value,
        #[case] served_by: &str,
    ) {
        let registry = registry(json!([
            {"model_name": "model_name_T_1", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "team", "team_id": "T", "team_public_model_name": "or/*",
                            "wildcard_order": 3, "access_groups": ["team-group"]}},
            {"model_name": "or/google/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "shared", "wildcard_order": 1, "access_groups": ["restricted"]}},
            {"model_name": "or/google/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "late", "wildcard_order": 5, "access_groups": ["late"]}},
        ]));
        let model = "or/google/gemini";
        let allowed: Option<Vec<String>> = serde_json::from_value(allowed_models).unwrap();
        let routed = Lookup::new(&registry).wildcard_route(
            model,
            Some("T"),
            allowed.as_deref(),
            &[model.to_owned()],
            Timestamp::now(),
        );
        let ids: Vec<Value> = routed
            .iter()
            .filter_map(|row| row.wire().pointer("/pattern/model_info/id").cloned())
            .collect();
        assert_eq!(ids.first(), Some(&json!(served_by)));
    }

    #[rstest::rstest]
    #[case::team_route_keeps_its_order(
        json!([["or/*", "a", "T", null], ["or/*", "b", "T", 1], ["or/google/*", "c", null, 2]]),
        &["a", "b"]
    )]
    #[case::proxy_wide_route_keeps_its_order(
        json!([["or/*", "a", "T", 3], ["or/google/*", "b", null, 5], ["or/google/*", "c", null, 1]]),
        &["b", "c"]
    )]
    #[case::broader_proxy_wide_pattern_is_not_consulted(
        json!([["or/*", "a", "T", null], ["or/*", "b", null, 1], ["or/google/*", "c", null, null]]),
        &["a"]
    )]
    #[case::member_of_another_team_is_not_consulted(
        json!([["or/*", "a", "T", null], ["or/google/*", "b", "U", 1], ["or/google/*", "c", null, null]]),
        &["a"]
    )]
    #[case::proxy_wide_route_serves_only_members_the_team_may_use(
        json!([["or/*", "a", "T", 3], ["or/google/*", "b", "U", 1], ["or/google/*", "c", null, 2]]),
        &["c"]
    )]
    fn the_winning_wildcard_route_lists_its_deployments_in_their_own_order(
        #[case] routes: Value,
        #[case] served_by: &[&str],
    ) {
        let entries: Vec<Value> = routes
            .as_array()
            .unwrap()
            .iter()
            .map(|route| {
                let public = route[2].as_str().map(|_| route[0].clone());
                let name = public.as_ref().map_or(route[0].clone(), |_| json!(format!("model_name_T_{}", route[1])));
                json!({"model_name": name, "litellm_params": {"model": "openai/*"},
                       "model_info": {"id": route[1], "team_id": route[2], "team_public_model_name": public,
                                      "wildcard_order": route[3]}})
            })
            .collect();
        let registry = registry(Value::Array(entries));
        let model = "or/google/gemini";
        let routed = Lookup::new(&registry).wildcard_route(
            model,
            Some("T"),
            Some(&[]),
            &[model.to_owned()],
            Timestamp::now(),
        );
        let ids: Vec<Value> = routed
            .iter()
            .filter_map(|row| row.wire().pointer("/pattern/model_info/id").cloned())
            .collect();
        assert_eq!(ids, served_by);
    }

    #[rstest::rstest]
    #[case::bare_name_the_teams_pattern_matches_as_spelled("gpt-4o-mini", Some("T"), "team")]
    #[case::name_spelled_under_its_provider("openai/gpt-4o-mini", Some("T"), "shared")]
    #[case::bare_name_without_a_team("gpt-4o-mini", None, "shared")]
    fn a_lookup_tries_the_provider_spelling_only_where_resolution_does(
        #[case] model: &str,
        #[case] team_id: Option<&str>,
        #[case] served_by: &str,
    ) {
        let registry = registry(json!([
            {"model_name": "model_name_T_1", "litellm_params": {"model": "azure/gpt-*"},
             "model_info": {"id": "team", "team_id": "T", "team_public_model_name": "gpt-*"}},
            {"model_name": "openai/gpt-*", "litellm_params": {"model": "openai/gpt-*"},
             "model_info": {"id": "shared", "wildcard_order": 1}},
        ]));
        let lookup = Lookup::new(&registry);
        let requests = [model.to_owned(), format!("openai/{model}")];
        let routed: Vec<Value> = lookup
            .wildcard_route(model, team_id, Some(&[]), &requests, Timestamp::now())
            .iter()
            .filter_map(|row| row.wire().pointer("/pattern/model_info/id").cloned())
            .collect();
        let candidates =
            lookup.candidate_ids(model, team_id, Some(&[]), None, &requests, Timestamp::now());
        assert_eq!(
            (routed, candidates.unwrap_or_default()),
            (vec![json!(served_by)], vec![served_by.to_owned()])
        );
    }

    #[rstest::rstest]
    #[case::reserved_for_another_team("U", "team")]
    #[case::reserved_for_the_team("T", "shared")]
    fn a_proxy_wide_wildcard_order_routes_a_team_only_when_its_access_window_admits_the_team(
        #[case] reserved_for: &str,
        #[case] served_by: &str,
    ) {
        let registry = registry(json!([
            {"model_name": "model_name_T_1", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "team", "team_id": "T", "team_public_model_name": "or/*"}},
            {"model_name": "or/google/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "shared", "wildcard_order": 1, "access_windows": [
                {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": [reserved_for]},
                {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": [reserved_for]},
             ]}},
        ]));
        let model = "or/google/gemini";
        let now = "2026-01-01T09:00:00Z".parse().unwrap();
        let routed = Lookup::new(&registry).wildcard_route(
            model,
            Some("T"),
            Some(&[]),
            &[model.to_owned()],
            now,
        );
        let ids: Vec<Value> = routed
            .iter()
            .filter_map(|row| row.wire().pointer("/pattern/model_info/id").cloned())
            .collect();
        assert_eq!(ids, [json!(served_by)]);
    }

    #[rstest::rstest]
    fn a_proxy_wide_wildcard_order_routes_a_team_only_the_deployments_it_may_call() {
        let registry = registry(json!([
            {"model_name": "model_name_T_1", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "team", "team_id": "T", "team_public_model_name": "or/*"}},
            {"model_name": "or/google/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "owned_by_u", "team_id": "U", "wildcard_order": 1}},
            {"model_name": "or/google/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "closed", "wildcard_order": 1, "access_windows": [
                {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": ["U"]},
                {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": ["U"]},
             ]}},
            {"model_name": "or/google/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "open", "wildcard_order": 2}},
        ]));
        let model = "or/google/gemini";
        let now = "2026-01-01T09:00:00Z".parse().unwrap();
        let routed = Lookup::new(&registry).wildcard_route(
            model,
            Some("T"),
            Some(&[]),
            &[model.to_owned()],
            now,
        );
        let ids: Vec<Value> = routed
            .iter()
            .filter_map(|row| row.wire().pointer("/pattern/model_info/id").cloned())
            .collect();
        assert_eq!(ids, [json!("open")]);
    }

    fn entry(name: &str, id: &str, info: Value) -> Value {
        let mut info = info.as_object().cloned().unwrap_or_default();
        info.insert("id".to_owned(), json!(id));
        json!({"model_name": name, "litellm_params": {"model": format!("openai/{id}")}, "model_info": info})
    }

    fn at(position: usize) -> Row {
        Row::At {
            position,
            name: None,
            group: None,
        }
    }

    #[test]
    fn all_prefers_the_teams_public_name_then_the_group() {
        let registry = registry(json!([
            entry("gpt", "a", json!({})),
            entry(
                "team-gpt",
                "t",
                json!({"team_id": "T", "team_public_model_name": "gpt"})
            ),
            entry("gpt", "b", json!({"team_id": "U"})),
        ]));
        let lookup = Lookup::new(&registry);
        assert_eq!(lookup.all("gpt", Some("T"), None), vec![at(1)]);
        assert_eq!(lookup.all("gpt", Some("V"), None), vec![at(0)]);
        assert_eq!(lookup.all("gpt", None, None), vec![at(0), at(2)]);
        assert_eq!(lookup.all("missing", None, None), vec![]);
    }

    #[test]
    fn a_junk_position_is_handed_back_to_raise() {
        let mut registry = registry(json!([entry("gpt", "a", json!({}))]));
        let mut model_name = registry.host_indexes().model_name.clone();
        model_name.insert("gpt".to_owned(), json!([0, "x"]));
        let changes = crate::registry::ChangeSet {
            host_index: Some(crate::host_index::IndexWrite {
                model_name: Some(model_name),
                ..Default::default()
            }),
            ..Default::default()
        };
        registry = registry.apply(&changes, None).unwrap();
        let lookup = Lookup::new(&registry);
        assert_eq!(lookup.all("gpt", None, None), vec![Row::Raw(json!("x"))]);
    }

    #[test]
    fn the_model_list_lists_aliases_and_groups_then_every_deployment() {
        let registry = registry(json!([
            entry("gpt", "a", json!({"access_groups": ["g1"]})),
            entry("claude", "b", json!({})),
        ]));
        let lookup = Lookup::new(&registry);
        let scope = ListScope {
            aliases: vec![AliasItem {
                alias: "fast".to_owned(),
                target: "gpt".to_owned(),
            }],
            groups: vec![CallableGroup {
                name: "pool".to_owned(),
                members: vec!["gpt".to_owned(), "claude".to_owned()],
            }],
            wildcard: Vec::new(),
            only: None,
        };
        let rows = lookup.model_list(None, None, &scope);
        assert_eq!(rows.len(), 5);
        assert_eq!(
            rows[0],
            Row::At {
                position: 0,
                name: Some("fast".to_owned()),
                group: None
            }
        );
        assert_eq!(
            lookup.model_names(None, &scope).unwrap(),
            ["fast", "pool", "pool", "gpt", "claude"]
        );
        assert_eq!(
            lookup.access_groups(None, None, None, &scope).unwrap(),
            vec![("g1".to_owned(), vec!["fast".to_owned(), "gpt".to_owned()])]
        );
    }
}

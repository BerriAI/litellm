//! Principal permission merge (design §8.10.7): every layer narrows, an unset layer inherits.

use std::collections::{BTreeMap, BTreeSet};

use crate::ids::{McpServerId, McpToolsetId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriState {
    #[default]
    Inherit,
    On,
    Off,
}

/// One layer's `mcp_permissions` row. `None` means "inherit", a set is a whitelist.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct McpPermissionSet {
    pub servers: Option<BTreeSet<McpServerId>>,
    pub toolsets: Option<BTreeSet<McpToolsetId>>,
    pub tool_allow: Option<BTreeMap<McpServerId, BTreeSet<String>>>,
    pub tool_block: BTreeSet<(McpServerId, String)>,
    pub tool_search: TriState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layer {
    Org,
    Team,
    Project,
    Key,
    EndUser,
    User,
    Agent,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Effective {
    pub servers: BTreeSet<McpServerId>,
    pub toolsets: Option<BTreeSet<McpToolsetId>>,
    pub tool_allow: BTreeMap<McpServerId, BTreeSet<String>>,
    pub tool_block: BTreeSet<(McpServerId, String)>,
    pub tool_search: TriState,
}

fn intersect<T: Ord + Clone>(acc: Option<BTreeSet<T>>, layer: &BTreeSet<T>) -> BTreeSet<T> {
    match acc {
        None => layer.clone(),
        Some(set) => set.intersection(layer).cloned().collect(),
    }
}

/// The `user` layer applies only to requests without a key.
pub fn effective(
    visible: &BTreeSet<McpServerId>,
    layers: &[(Layer, McpPermissionSet)],
) -> Effective {
    let has_key = layers.iter().any(|(layer, _)| *layer == Layer::Key);
    let mut ordered: Vec<&(Layer, McpPermissionSet)> = layers
        .iter()
        .filter(|(layer, _)| !(has_key && *layer == Layer::User))
        .collect();
    ordered.sort_by_key(|(layer, _)| *layer);

    let mut servers = visible.clone();
    let mut toolsets: Option<BTreeSet<McpToolsetId>> = None;
    let mut tool_allow: BTreeMap<McpServerId, BTreeSet<String>> = BTreeMap::new();
    let mut tool_block = BTreeSet::new();
    let mut tool_search = TriState::Inherit;
    for (_, set) in ordered {
        if let Some(allowed) = &set.servers {
            servers = servers.intersection(allowed).copied().collect();
        }
        if let Some(allowed) = &set.toolsets {
            toolsets = Some(intersect(toolsets, allowed));
        }
        for (server, tools) in set.tool_allow.iter().flatten() {
            let merged = intersect(tool_allow.remove(server), tools);
            tool_allow.insert(*server, merged);
        }
        tool_block.extend(set.tool_block.iter().cloned());
        if set.tool_search != TriState::Inherit {
            tool_search = set.tool_search;
        }
    }
    Effective {
        servers,
        toolsets,
        tool_allow,
        tool_block,
        tool_search,
    }
}

/// The tools a toolset lists per server.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolsetDef {
    pub tools: BTreeMap<McpServerId, BTreeSet<String>>,
}

/// A toolset is both a grant unit and a scope: inside it only its tools exist, and the
/// principal's own permissions still apply on top.
pub fn toolset_scope(effective: &Effective, toolset: &ToolsetDef) -> Effective {
    let servers: BTreeSet<McpServerId> = effective
        .servers
        .iter()
        .filter(|server| toolset.tools.contains_key(server))
        .copied()
        .collect();
    let tool_allow = toolset
        .tools
        .iter()
        .filter(|(server, _)| servers.contains(server))
        .map(|(server, tools)| {
            let narrowed = match effective.tool_allow.get(server) {
                Some(existing) => existing.intersection(tools).cloned().collect(),
                None => tools.clone(),
            };
            (*server, narrowed)
        })
        .collect();
    Effective {
        servers,
        tool_allow,
        ..effective.clone()
    }
}

fn within<T: Ord>(upper: &Option<BTreeSet<T>>, set: &Option<BTreeSet<T>>) -> bool {
    match (upper, set) {
        (Some(upper), Some(set)) => set.is_subset(upper),
        (Some(_), None) | (None, _) => true,
    }
}

/// Whether `set` only narrows `upper` (design §8.10.7: every layer narrows, none widens). An
/// inherited (`None`) whitelist narrows trivially; a whitelist must lie inside the upper one; a
/// per-server tool whitelist must lie inside the upper one for the same server and name only
/// servers the upper layer allows; tool search may not be switched on under a layer that
/// switched it off. Blocks only ever add, so they cannot widen.
pub fn narrows(upper: &McpPermissionSet, set: &McpPermissionSet) -> bool {
    if !within(&upper.servers, &set.servers) || !within(&upper.toolsets, &set.toolsets) {
        return false;
    }
    if let (Some(servers), Some(allow)) = (&upper.servers, &set.tool_allow)
        && !allow.keys().all(|server| servers.contains(server))
    {
        return false;
    }
    if let (Some(upper_allow), Some(allow)) = (&upper.tool_allow, &set.tool_allow)
        && !allow.iter().all(|(server, tools)| {
            upper_allow
                .get(server)
                .is_none_or(|upper_tools| tools.is_subset(upper_tools))
        })
    {
        return false;
    }
    !(upper.tool_search == TriState::Off && set.tool_search == TriState::On)
}

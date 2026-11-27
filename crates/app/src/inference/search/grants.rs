//! Which search tool a name means for a caller, and which tools a caller may use.

use std::collections::BTreeMap;

use litellm_domain::ids::OrgId;
use litellm_domain::platform::search::SearchToolAllowance;
use litellm_ports::platform::StoredSearchTool;

/// The tool `name` means for a caller of `org`: the organization's own tool before a global tool of
/// the same name, and none when the allowance does not permit the name.
pub fn resolve(
    visible: Vec<StoredSearchTool>,
    org: OrgId,
    allowance: &SearchToolAllowance,
    name: &str,
) -> Option<StoredSearchTool> {
    if !allowance.permits(name) {
        return None;
    }
    let mut named: Vec<StoredSearchTool> = visible
        .into_iter()
        .filter(|tool| tool.name == name)
        .collect();
    named.sort_by_key(|tool| tool.owner_org != Some(org));
    named.into_iter().next()
}

/// Every name the caller may use, each as the tool it resolves to.
pub fn usable(
    visible: Vec<StoredSearchTool>,
    org: OrgId,
    allowance: &SearchToolAllowance,
) -> Vec<StoredSearchTool> {
    let mut by_name: BTreeMap<String, StoredSearchTool> = BTreeMap::new();
    for tool in visible
        .into_iter()
        .filter(|tool| allowance.permits(&tool.name))
    {
        let shadowed = by_name
            .get(&tool.name)
            .is_some_and(|held| held.owner_org == Some(org));
        if !shadowed {
            by_name.insert(tool.name.clone(), tool);
        }
    }
    by_name.into_values().collect()
}

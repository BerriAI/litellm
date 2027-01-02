//! When a NULL `mcp_servers` is "never set" and when it reads as the empty list.

use litellm_repositories::ObjectPermission;
use rstest::rstest;

#[rstest]
#[case::null_alone("null", "[]", "[]", "null", None)]
#[case::access_group("null", r#"["group"]"#, "[]", "null", Some(vec![]))]
#[case::toolset("null", "[]", r#"["toolset"]"#, "null", Some(vec![]))]
#[case::tool_permissions("null", "[]", "[]", r#"{"server": ["tool"]}"#, Some(vec![]))]
#[case::empty_tool_permissions("null", "[]", "[]", "{}", None)]
#[case::null_arrays("null", "null", "null", "null", None)]
#[case::empty_list("[]", "[]", "[]", "null", Some(vec![]))]
#[case::a_list(r#"["server"]"#, r#"["group"]"#, "[]", "null", Some(vec!["server".to_owned()]))]
fn a_null_server_list_is_never_set_only_on_a_row_nothing_else_scopes(
    #[case] servers: &str,
    #[case] groups: &str,
    #[case] toolsets: &str,
    #[case] tools: &str,
    #[case] read: Option<Vec<String>>,
) {
    let row: ObjectPermission = serde_json::from_str(&format!(
        r#"{{"object_permission_id": "p", "mcp_servers": {servers}, "mcp_access_groups": {groups},
            "mcp_toolsets": {toolsets}, "mcp_tool_permissions": {tools}, "vector_stores": null, "agents": null,
            "agent_access_groups": null, "models": null, "blocked_tools": null, "search_tools": null,
            "skills": null}}"#
    ))
    .expect("a row");

    assert_eq!(row.as_read().mcp_servers, read);
}

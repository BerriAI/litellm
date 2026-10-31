use std::collections::BTreeMap;

use litellm_domain::ids::{
    AgentId, ContainerId, GuardrailId, McpServerId, McpToolId, ModelGroupId, PassthroughEndpointId,
    SandboxProfileId, SearchToolId, VectorStoreId,
};
use litellm_domain::resource::{ResourceKind, ResourceRef, TargetRef};
use ulid::Ulid;

fn u(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

#[test]
fn kind_as_str_is_snake_case() {
    let cases = [
        (ResourceKind::ModelGroup, "model_group"),
        (ResourceKind::McpServer, "mcp_server"),
        (ResourceKind::McpTool, "mcp_tool"),
        (ResourceKind::SearchTool, "search_tool"),
        (ResourceKind::VectorStore, "vector_store"),
        (ResourceKind::Guardrail, "guardrail"),
        (ResourceKind::Agent, "agent"),
        (ResourceKind::Passthrough, "passthrough"),
        (ResourceKind::Container, "container"),
        (ResourceKind::SandboxProfile, "sandbox_profile"),
    ];
    for (kind, s) in cases {
        assert_eq!(kind.as_str(), s);
        assert_eq!(serde_json::to_string(&kind).unwrap(), format!("\"{s}\""));
    }
}

#[test]
fn resource_ref_kind_maps_every_variant() {
    let cases = [
        (
            ResourceRef::ModelGroup(ModelGroupId::new(u(1))),
            ResourceKind::ModelGroup,
        ),
        (
            ResourceRef::McpServer(McpServerId::new(u(1))),
            ResourceKind::McpServer,
        ),
        (
            ResourceRef::McpTool(McpToolId::new(u(1))),
            ResourceKind::McpTool,
        ),
        (
            ResourceRef::SearchTool(SearchToolId::new(u(1))),
            ResourceKind::SearchTool,
        ),
        (
            ResourceRef::VectorStore(VectorStoreId::new(u(1))),
            ResourceKind::VectorStore,
        ),
        (
            ResourceRef::Guardrail(GuardrailId::new(u(1))),
            ResourceKind::Guardrail,
        ),
        (ResourceRef::Agent(AgentId::new(u(1))), ResourceKind::Agent),
        (
            ResourceRef::Passthrough(PassthroughEndpointId::new(u(1))),
            ResourceKind::Passthrough,
        ),
        (
            ResourceRef::Container(ContainerId::new(u(1))),
            ResourceKind::Container,
        ),
        (
            ResourceRef::SandboxProfile(SandboxProfileId::new(u(1))),
            ResourceKind::SandboxProfile,
        ),
    ];
    for (r, k) in cases {
        assert_eq!(r.kind(), k);
        assert_eq!(r.to_string(), format!("{} {}", k.as_str(), u(1)));
    }
}

#[test]
fn resource_ref_is_ordered_and_usable_as_btreemap_key() {
    let a = ResourceRef::ModelGroup(ModelGroupId::new(u(2)));
    let b = ResourceRef::ModelGroup(ModelGroupId::new(u(1)));
    let c = ResourceRef::Agent(AgentId::new(u(0)));
    let mut m = BTreeMap::new();
    m.insert(a, 1);
    m.insert(b, 2);
    m.insert(c, 3);
    let keys: Vec<_> = m.keys().copied().collect();
    assert_eq!(keys, vec![b, a, c]);
}

#[test]
fn resource_ref_serde_roundtrip() {
    let r = ResourceRef::McpTool(McpToolId::new(u(5)));
    let json = serde_json::to_string(&r).unwrap();
    assert_eq!(serde_json::from_str::<ResourceRef>(&json).unwrap(), r);
}

#[test]
fn target_ref_roundtrips_every_variant() {
    for t in [
        TargetRef::ModelGroup(ModelGroupId::new(u(1))),
        TargetRef::SearchTool(SearchToolId::new(u(9))),
        TargetRef::VectorStore(VectorStoreId::new(u(1))),
        TargetRef::Passthrough(PassthroughEndpointId::new(u(1))),
    ] {
        let json = serde_json::to_string(&t).unwrap();
        assert_eq!(serde_json::from_str::<TargetRef>(&json).unwrap(), t);
    }
}

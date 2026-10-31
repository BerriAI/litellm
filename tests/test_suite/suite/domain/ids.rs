use std::str::FromStr;

use litellm_domain::ids::{
    AgentId, ApiKeyId, CatalogVersionId, ContainerId, CredentialId, DeploymentId, EndUserRef,
    EventId, GuardrailId, IdError, McpServerId, McpToolId, ModelGroupId, OperationId, OrgId,
    PassthroughEndpointId, ProjectId, RequestId, ResponseId, SandboxProfileId, SearchToolId,
    ServiceAccountId, TagId, TeamId, UserId, VectorStoreId,
};
use ulid::Ulid;

#[test]
fn request_id_is_req_prefixed_ulid_with_recoverable_time() {
    let u = Ulid::from_parts(1_793_491_200_000, 42); // 2026-11-01T00:00:00Z
    let id = RequestId::from_ulid(u);
    let s = id.to_string();
    assert!(s.starts_with("req_") && s.len() == 30);
    assert_eq!(RequestId::from_str(&s).unwrap(), id);
    assert_eq!(id.timestamp_ms(), 1_793_491_200_000);
    assert_eq!(id.ulid(), u);
}

#[test]
fn request_id_parsing_rejects_wrong_prefix_and_bad_ulid() {
    assert_eq!(
        RequestId::from_str("resp_01JBX0000000000000000000AA"),
        Err(IdError::MissingPrefix { expected: "req_" })
    );
    assert_eq!(
        RequestId::from_str("req_not-a-ulid"),
        Err(IdError::InvalidUlid)
    );
    assert!(ResponseId::from_str("resp_01JBX0000000000000000000AA").is_ok());
}

#[test]
fn response_id_roundtrip_and_prefix() {
    let u = Ulid::from_parts(1_793_491_200_000, 7);
    let id = ResponseId::from_ulid(u);
    let s = id.to_string();
    assert!(s.starts_with("resp_") && s.len() == 31);
    assert_eq!(ResponseId::from_str(&s).unwrap(), id);
    assert_eq!(id.ulid(), u);
    assert_eq!(id.timestamp_ms(), 1_793_491_200_000);
    assert_eq!(
        ResponseId::from_str("req_01JBX0000000000000000000AA"),
        Err(IdError::MissingPrefix { expected: "resp_" })
    );
}

#[test]
fn prefixed_ids_serialize_as_prefixed_strings() {
    let id = RequestId::from_ulid(Ulid::from_parts(1_793_491_200_000, 42));
    let json = serde_json::to_string(&id).unwrap();
    assert_eq!(json, format!("\"{id}\""));
    assert_eq!(serde_json::from_str::<RequestId>(&json).unwrap(), id);
    assert!(serde_json::from_str::<RequestId>("\"nope\"").is_err());
    // an id is a JSON string, never a number
    assert!(serde_json::from_str::<RequestId>("42").is_err());
}

macro_rules! entity_id_roundtrip {
    ($($name:ident),* $(,)?) => {$(
        {
            let u = Ulid::from_parts(1_793_491_200_000, 99);
            let id = $name::new(u);
            assert_eq!(id.ulid(), u);
            assert_eq!(id.to_string(), u.to_string());
            assert_eq!($name::from_str(&u.to_string()).unwrap(), id);
            assert_eq!($name::from_str("bad"), Err(IdError::InvalidUlid));
            let json = serde_json::to_string(&id).unwrap();
            assert_eq!(json, format!("\"{u}\""));
            assert_eq!(serde_json::from_str::<$name>(&json).unwrap(), id);
            assert!(id <= id);
        }
    )*};
}

#[test]
fn every_entity_id_is_a_bare_ulid_newtype() {
    entity_id_roundtrip!(
        OrgId,
        TeamId,
        ProjectId,
        UserId,
        ApiKeyId,
        ServiceAccountId,
        TagId,
        ModelGroupId,
        DeploymentId,
        CredentialId,
        McpServerId,
        McpToolId,
        SearchToolId,
        VectorStoreId,
        GuardrailId,
        AgentId,
        PassthroughEndpointId,
        SandboxProfileId,
        ContainerId,
        OperationId,
        EventId,
        CatalogVersionId,
    );
}

#[test]
fn end_user_ref_rejects_empty_and_keeps_external_identifier() {
    assert_eq!(EndUserRef::new(""), Err(IdError::Empty));
    let r = EndUserRef::new("customer-42").unwrap();
    assert_eq!(r.as_str(), "customer-42");
}

#[test]
fn id_error_display() {
    assert_eq!(IdError::Empty.to_string(), "identifier is empty");
    assert_eq!(IdError::InvalidUlid.to_string(), "invalid ulid");
    assert_eq!(
        IdError::MissingPrefix { expected: "req_" }.to_string(),
        "missing prefix `req_`"
    );
}

#[test]
fn id_prefix_constants() {
    assert_eq!(RequestId::PREFIX, "req_");
    assert_eq!(ResponseId::PREFIX, "resp_");
}

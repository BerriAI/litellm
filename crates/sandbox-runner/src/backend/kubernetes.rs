//! Kubernetes manifests for stdio instances: one Pod, one Secret and one default-deny
//! NetworkPolicy per instance. Pure generation: the cluster client is deployment specific and
//! registered as live debt (G19).

use std::net::IpAddr;

use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::stdio::{ImageRef, Runtime, StdioSpec};
use litellm_domain::sandbox::egress::ip_always_denied;
use serde_json::{Value, json};

use super::BackendError;

const RUN_AS: u64 = 65532;

#[derive(Debug, Clone)]
pub struct KubernetesPolicy {
    pub namespace: String,
    pub allowed_registries: Vec<String>,
    pub package_base_image: Option<String>,
}

fn names(instance: InstanceId) -> String {
    format!("sbx-{}", instance.to_string().to_ascii_lowercase())
}

fn image_of(spec: &StdioSpec, policy: &KubernetesPolicy) -> Result<String, BackendError> {
    let reference = match &spec.runtime {
        Runtime::Image { reference } => reference.clone(),
        Runtime::Package { .. } => policy
            .package_base_image
            .as_deref()
            .and_then(ImageRef::parse)
            .ok_or_else(|| {
                BackendError::Unsupported("no digest-pinned package base image".to_owned())
            })?,
    };
    super::docker::check_image(&reference, &policy.allowed_registries)?;
    Ok(reference.as_str().to_owned())
}

pub fn secret_manifest(
    instance: InstanceId,
    env: &[(String, litellm_util::secret::SecretValue)],
    policy: &KubernetesPolicy,
) -> Value {
    let data: serde_json::Map<String, Value> = env
        .iter()
        .map(|(name, value)| (name.clone(), Value::String(value.expose().to_owned())))
        .collect();
    json!({
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": { "name": names(instance), "namespace": policy.namespace },
        "type": "Opaque",
        "stringData": data,
    })
}

pub fn pod_manifest(
    instance: InstanceId,
    spec: &StdioSpec,
    policy: &KubernetesPolicy,
) -> Result<Value, BackendError> {
    let image = image_of(spec, policy)?;
    let resources = &spec.resources;
    let memory = format!("{}Mi", resources.memory_mib);
    let disk = format!("{}Mi", resources.tmp_disk_mib);
    let cpu = format!("{}m", resources.cpu_millis);
    Ok(json!({
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": names(instance),
            "namespace": policy.namespace,
            "labels": { "litellm.sandbox/instance": names(instance) },
        },
        "spec": {
            "automountServiceAccountToken": false,
            "hostNetwork": false,
            "hostPID": false,
            "hostIPC": false,
            "enableServiceLinks": false,
            "restartPolicy": "Never",
            "activeDeadlineSeconds": resources.max_lifetime.as_secs(),
            "securityContext": {
                "runAsNonRoot": true,
                "runAsUser": RUN_AS,
                "runAsGroup": RUN_AS,
                "seccompProfile": { "type": "RuntimeDefault" },
            },
            "containers": [{
                "name": "mcp",
                "image": image,
                "command": [spec.command.clone()],
                "args": spec.args.clone(),
                "stdin": true,
                "envFrom": [{ "secretRef": { "name": names(instance) } }],
                "securityContext": {
                    "allowPrivilegeEscalation": false,
                    "readOnlyRootFilesystem": true,
                    "privileged": false,
                    "capabilities": { "drop": ["ALL"] },
                },
                "resources": {
                    "requests": { "cpu": cpu, "memory": memory },
                    "limits": { "cpu": cpu, "memory": memory, "ephemeral-storage": disk },
                },
                "volumeMounts": [{ "name": "tmp", "mountPath": "/tmp" }],
            }],
            "volumes": [{ "name": "tmp", "emptyDir": { "sizeLimit": disk } }],
        },
    }))
}

/// Default-deny NetworkPolicy: no ingress, and egress only to the resolved addresses of the
/// allowlist. An address in the always-denied set (metadata, cluster-internal, loopback) is
/// dropped even when the spec lists it.
pub fn network_policy_manifest(
    instance: InstanceId,
    resolved: &[(IpAddr, u16)],
    policy: &KubernetesPolicy,
) -> Value {
    let rules: Vec<Value> = resolved
        .iter()
        .filter(|(ip, port)| !ip_always_denied(*ip) && *port != 0)
        .map(|(ip, port)| {
            let prefix = if ip.is_ipv4() { 32 } else { 128 };
            json!({
                "to": [{ "ipBlock": { "cidr": format!("{ip}/{prefix}") } }],
                "ports": [{ "protocol": "TCP", "port": port }],
            })
        })
        .collect();
    json!({
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": { "name": names(instance), "namespace": policy.namespace },
        "spec": {
            "podSelector": { "matchLabels": { "litellm.sandbox/instance": names(instance) } },
            "policyTypes": ["Ingress", "Egress"],
            "ingress": [],
            "egress": rules,
        },
    })
}

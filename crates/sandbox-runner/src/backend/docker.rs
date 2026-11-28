//! Docker container bodies for stdio instances. Pure generation: the Docker Engine client that
//! creates and attaches the container is deployment specific and registered as live debt (G18).

use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::stdio::{Ecosystem, ImageRef, Runtime, StdioSpec};
use serde_json::{Value, json};

use super::BackendError;

type ImageChoice = (String, Option<(&'static str, String)>);

const MIB: u64 = 1024 * 1024;
const NANO_CPUS_PER_MILLI: u64 = 1_000_000;

#[derive(Debug, Clone)]
pub struct DockerPolicy {
    pub network: String,
    pub user: String,
    pub allowed_registries: Vec<String>,
    pub package_base_image: Option<String>,
    pub package_mirrors: Vec<String>,
    pub egress_proxy: Option<String>,
}

fn registry_of(reference: &str) -> &str {
    match reference.split_once('/') {
        Some((first, _)) if first.contains(['.', ':']) || first == "localhost" => first,
        _ => "docker.io",
    }
}

pub fn check_image(
    reference: &ImageRef,
    allowed_registries: &[String],
) -> Result<(), BackendError> {
    let registry = registry_of(reference.as_str());
    if allowed_registries.iter().any(|allowed| allowed == registry) {
        Ok(())
    } else {
        Err(BackendError::Unsupported(
            "the image registry is not allowed".to_owned(),
        ))
    }
}

fn mirror_env(ecosystem: Ecosystem, mirror: &str) -> Result<(&'static str, String), BackendError> {
    match ecosystem {
        Ecosystem::Npm => Ok(("NPM_CONFIG_REGISTRY", mirror.to_owned())),
        Ecosystem::Pypi => Ok(("UV_INDEX_URL", mirror.to_owned())),
        Ecosystem::Deno => Err(BackendError::Unsupported(
            "no package mirror mapping for deno".to_owned(),
        )),
    }
}

fn image_and_mirror(spec: &StdioSpec, policy: &DockerPolicy) -> Result<ImageChoice, BackendError> {
    match &spec.runtime {
        Runtime::Image { reference } => {
            check_image(reference, &policy.allowed_registries)?;
            Ok((reference.as_str().to_owned(), None))
        }
        Runtime::Package { ecosystem, .. } => {
            let base = policy
                .package_base_image
                .as_deref()
                .and_then(ImageRef::parse)
                .ok_or_else(|| {
                    BackendError::Unsupported("no digest-pinned package base image".to_owned())
                })?;
            check_image(&base, &policy.allowed_registries)?;
            let mirror = policy.package_mirrors.first().ok_or_else(|| {
                BackendError::Unsupported("no package mirror is configured".to_owned())
            })?;
            Ok((
                base.as_str().to_owned(),
                Some(mirror_env(*ecosystem, mirror)?),
            ))
        }
    }
}

/// The container create body: all capabilities dropped, read-only root, no new privileges,
/// non-root user, bounded memory, pids and CPU, no privileged flag and no host mounts. An
/// instance without egress targets gets no network at all.
pub fn container_body(
    instance: InstanceId,
    spec: &StdioSpec,
    env: &[(String, litellm_util::secret::SecretValue)],
    policy: &DockerPolicy,
) -> Result<Value, BackendError> {
    let (image, mirror) = image_and_mirror(spec, policy)?;
    let has_egress = !spec.egress.is_empty();
    let mut variables: Vec<String> = env
        .iter()
        .map(|(name, value)| format!("{name}={}", value.expose()))
        .collect();
    variables.extend(mirror.map(|(name, value)| format!("{name}={value}")));
    if has_egress && let Some(proxy) = &policy.egress_proxy {
        variables.push(format!("HTTPS_PROXY={proxy}"));
        variables.push(format!("HTTP_PROXY={proxy}"));
    }
    let resources = &spec.resources;
    let tmp_options = format!(
        "rw,noexec,nosuid,size={}m",
        u64::from(resources.tmp_disk_mib)
    );
    Ok(json!({
        "Image": image,
        "Cmd": std::iter::once(spec.command.clone()).chain(spec.args.iter().cloned()).collect::<Vec<_>>(),
        "Env": variables,
        "User": policy.user,
        "OpenStdin": true,
        "StdinOnce": false,
        "AttachStdin": true,
        "AttachStdout": true,
        "Tty": false,
        "Labels": { "litellm.sandbox.instance": instance.to_string() },
        "NetworkDisabled": !has_egress,
        "HostConfig": {
            "Privileged": false,
            "ReadonlyRootfs": true,
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges:true"],
            "NetworkMode": if has_egress { policy.network.as_str() } else { "none" },
            "Memory": u64::from(resources.memory_mib) * MIB,
            "MemorySwap": u64::from(resources.memory_mib) * MIB,
            "PidsLimit": resources.pids,
            "NanoCpus": u64::from(resources.cpu_millis) * NANO_CPUS_PER_MILLI,
            "Tmpfs": { "/tmp": tmp_options },
            "AutoRemove": true,
            "PublishAllPorts": false,
        },
    }))
}

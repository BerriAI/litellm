//! The built-in plugins of the gateway as bindings of the plugin chain (design §8.6, §8.23): the
//! ones the operator turned on, in a fixed order, and nothing for the ones that are off. Every
//! one fails closed and may reject, because a request that cannot be compressed, given its skills
//! or answered by the sandbox must not go on as if it had been.

use std::sync::Arc;
use std::time::Duration;

use litellm_ports::clock::IdGen;
use litellm_ports::plugin::Plugin;
use litellm_ports::sandbox::{CodeExecRunner, SandboxCache};

use super::{DuringScope, FailureMode, PluginBinding, PluginMode};
use crate::platform::compression::{CompressionConfig, CompressionDeps, CompressionPlugin};
use crate::platform::skills::{SkillSource, SkillsInjectionPlugin};
use crate::sandbox::code_exec::CodeExecLoop;
use crate::sandbox::interception::CodeInterpreterInterceptionPlugin;

/// What `compression_interception` is built from.
pub struct CompressionParts {
    pub deps: CompressionDeps,
    pub config: CompressionConfig,
    /// How long the plugin may hold a call, the reruns of the model included.
    pub timeout: Duration,
}

/// What `litellm_skills` is built from.
pub struct SkillsParts<R> {
    pub source: Arc<dyn SkillSource>,
    pub code: CodeExecLoop<R>,
    pub timeout: Duration,
}

/// What `code_interpreter_interception` is built from.
pub struct InterceptionParts<R> {
    pub code: CodeExecLoop<R>,
    pub cache: Arc<dyn SandboxCache>,
    pub ids: Arc<dyn IdGen>,
    pub timeout: Duration,
}

/// The plugins that are on: `None` is off.
pub struct GatewayPluginParts<R> {
    pub compression: Option<CompressionParts>,
    pub skills: Option<SkillsParts<R>>,
    pub interception: Option<InterceptionParts<R>>,
}

fn binding(plugin: Arc<dyn Plugin>, timeout: Duration) -> PluginBinding {
    PluginBinding {
        plugin,
        failure_mode: FailureMode::FailClosed,
        timeout,
        mode: PluginMode::Blocking,
        requires_full_response: false,
        full_buffer_limit: None,
        during: DuringScope::PerAttempt,
    }
}

/// The bindings of the plugins that are on: compression, then skills, then the interception.
pub fn gateway_bindings<R: CodeExecRunner + 'static>(
    parts: GatewayPluginParts<R>,
) -> Vec<PluginBinding> {
    let mut bindings = Vec::new();
    if let Some(compression) = parts.compression {
        bindings.push(binding(
            Arc::new(CompressionPlugin::new(compression.deps, compression.config)),
            compression.timeout,
        ));
    }
    if let Some(skills) = parts.skills {
        bindings.push(binding(
            Arc::new(SkillsInjectionPlugin::new(skills.source, skills.code)),
            skills.timeout,
        ));
    }
    if let Some(interception) = parts.interception {
        bindings.push(binding(
            Arc::new(CodeInterpreterInterceptionPlugin::new(
                interception.code,
                interception.cache,
                interception.ids,
            )),
            interception.timeout,
        ));
    }
    bindings
}

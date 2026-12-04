//! The `litellm_skills` plugin (design §8.23.4): a request that names skills in
//! `container.skills[]` gets each stored skill as a tool and its instructions in the system
//! prompt; when a skill carries files, the model also gets the code execution tool, and its calls
//! are answered in the sandbox runner by the code execution loop.
//!
//! A skill is configuration data. Its text goes to one fixed place, the end of the system prompt,
//! and nothing in the user turns is read as a skill marker. A skill the caller may not use is
//! skipped with a warning exactly like one that does not exist.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use litellm_domain::ids::SkillId;
use litellm_domain::platform::limits::{
    MAX_SKILL_FILES, MAX_SKILL_RATIO, MAX_ZIP_BYTES, SKILL_RATIO_FLOOR_BYTES,
};
use litellm_domain::sandbox::harness_wire::CodeExecFile;
use litellm_ports::blob::{BlobError, BlobStore};
use litellm_ports::clock::IdGen;
use litellm_ports::documents::{ArchiveInspector, ZipLimits};
use litellm_ports::platform::{SearchModelSource, SkillRepo};
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginOutcome, PluginResult, PrincipalSummary, ResponseView,
};
use litellm_ports::sandbox::CodeExecRunner;
use serde_json::{Value, json};

use super::service::{SkillError, SkillService};
use crate::auth::Principal;
use crate::router::smart::Embedder;
use crate::sandbox::code_exec::{CodeExecLoop, TOOL_NAME, Wire};

pub const PLUGIN_ID: &str = "litellm_skills";
/// The prefix of the id of a skill the gateway stores; other ids are the provider's own.
pub const SKILL_ID_PREFIX: &str = "litellm_skill_";
const MOUNT_ROOT: &str = "skills";

/// A skill as the plugin uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillBundle {
    pub id: String,
    pub title: String,
    pub description: Option<String>,
    /// `SKILL.md`, `README.md` or the skill's instructions.
    pub content: Option<String>,
    /// The files of the archive with the skill folder stripped from their paths.
    pub files: Vec<CodeExecFile>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SkillSourceError {
    #[error("skills are unavailable")]
    Unavailable,
}

/// Where the plugin reads skills from.
pub trait SkillSource: Send + Sync {
    /// The skill `id` when `who` may use it; `None` for one that does not exist and for one that
    /// belongs to someone else, which the caller cannot tell apart.
    fn load<'a>(
        &'a self,
        who: &'a PrincipalSummary,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SkillBundle>, SkillSourceError>>;
}

/// The principal behind the summary a plugin sees.
pub trait CallerResolver: Send + Sync {
    fn resolve<'a>(&'a self, who: &'a PrincipalSummary) -> BoxFuture<'a, Option<Arc<Principal>>>;
}

/// [`SkillSource`] over the skill service: visibility is the service's own, so a skill of another
/// team or owner is `NotFound` here too.
pub struct ServiceSkills<R, B, I, E, M, G, P> {
    service: Arc<SkillService<R, B, I, E, M, G>>,
    inspector: Arc<I>,
    callers: P,
}

impl<R, B, I, E, M, G, P> ServiceSkills<R, B, I, E, M, G, P> {
    pub fn new(
        service: Arc<SkillService<R, B, I, E, M, G>>,
        inspector: Arc<I>,
        callers: P,
    ) -> ServiceSkills<R, B, I, E, M, G, P> {
        ServiceSkills {
            service,
            inspector,
            callers,
        }
    }
}

fn limits() -> ZipLimits {
    ZipLimits {
        max_archive_bytes: MAX_ZIP_BYTES,
        max_unpacked_bytes: MAX_ZIP_BYTES,
        max_files: MAX_SKILL_FILES,
        max_ratio: MAX_SKILL_RATIO,
        ratio_floor_bytes: SKILL_RATIO_FLOOR_BYTES,
    }
}

async fn collect(mut body: BoxStream<'_, Result<Bytes, BlobError>>) -> Option<Bytes> {
    let mut buf = BytesMut::new();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.ok()?;
        if u64::try_from(buf.len() + chunk.len()).ok()? > MAX_ZIP_BYTES {
            return None;
        }
        buf.extend_from_slice(&chunk);
    }
    Some(buf.freeze())
}

/// The path inside the skill folder, `None` for one that leaves it.
fn mount_path(entry: &str) -> Option<String> {
    let rest = match entry.split_once('/') {
        Some((_, rest)) => rest,
        None => entry,
    };
    let parts: Vec<&str> = rest.split('/').filter(|part| !part.is_empty()).collect();
    let unsafe_part = parts.iter().any(|part| *part == ".." || *part == ".");
    (!parts.is_empty() && !unsafe_part && !rest.starts_with('/')).then(|| parts.join("/"))
}

impl<R, B, I, E, M, G, P> ServiceSkills<R, B, I, E, M, G, P>
where
    R: SkillRepo,
    B: BlobStore,
    I: ArchiveInspector,
    E: Embedder,
    M: SearchModelSource,
    G: IdGen,
{
    async fn bundle(
        &self,
        caller: &Principal,
        id: SkillId,
        text_id: &str,
    ) -> Result<Option<SkillBundle>, SkillError> {
        let skill = match self.service.get(caller, id).await {
            Ok(skill) => skill,
            Err(SkillError::NotFound) => return Ok(None),
            Err(error) => return Err(error),
        };
        let title = skill
            .display_title
            .clone()
            .unwrap_or_else(|| text_id.to_owned());
        let mut content = skill.instructions.clone();
        let mut files = Vec::new();
        if skill.archive.is_some() {
            let archive = self.service.archive(caller, id).await?;
            let bytes = collect(archive).await.ok_or(SkillError::Unavailable)?;
            let body = || stream::once(std::future::ready(Ok(bytes.clone()))).boxed();
            let paths = self
                .inspector
                .list_files(body(), limits())
                .await
                .map_err(|_| SkillError::Unavailable)?;
            let markdown = |suffix: &str| paths.iter().find(|p| p.ends_with(suffix)).cloned();
            let doc = markdown("SKILL.md")
                .or_else(|| markdown("README.md"))
                .or_else(|| paths.iter().find(|p| p.ends_with(".md")).cloned());
            if let Some(path) = doc
                && let Ok(text) = self.inspector.read_entry(body(), &path, limits()).await
                && let Ok(text) = String::from_utf8(text.to_vec())
                && !text.is_empty()
            {
                content = Some(format!("## Skill: {title}\n\n{text}"));
            }
            for path in &paths {
                let Some(mount) = mount_path(path) else {
                    tracing::warn!(event = "skill_file_path_skipped", skill = text_id);
                    continue;
                };
                let data = self
                    .inspector
                    .read_entry(body(), path, limits())
                    .await
                    .map_err(|_| SkillError::Unavailable)?;
                files.push(CodeExecFile {
                    path: mount,
                    content_b64: STANDARD.encode(&data),
                });
            }
        }
        Ok(Some(SkillBundle {
            id: text_id.to_owned(),
            title,
            description: skill.description,
            content,
            files,
        }))
    }
}

impl<R, B, I, E, M, G, P> SkillSource for ServiceSkills<R, B, I, E, M, G, P>
where
    R: SkillRepo + 'static,
    B: BlobStore + 'static,
    I: ArchiveInspector + 'static,
    E: Embedder + 'static,
    M: SearchModelSource + 'static,
    G: IdGen + 'static,
    P: CallerResolver,
{
    fn load<'a>(
        &'a self,
        who: &'a PrincipalSummary,
        id: &'a str,
    ) -> BoxFuture<'a, Result<Option<SkillBundle>, SkillSourceError>> {
        Box::pin(async move {
            let Some(skill_id) = id
                .strip_prefix(SKILL_ID_PREFIX)
                .and_then(|ulid| ulid.parse::<SkillId>().ok())
            else {
                return Ok(None);
            };
            let Some(caller) = self.callers.resolve(who).await else {
                return Ok(None);
            };
            self.bundle(&caller, skill_id, id).await.map_err(|error| {
                tracing::error!(event = "skill_load_failed", %error);
                SkillSourceError::Unavailable
            })
        })
    }
}

pub struct SkillsInjectionPlugin<R> {
    skills: Arc<dyn SkillSource>,
    code: CodeExecLoop<R>,
}

impl<R: CodeExecRunner> SkillsInjectionPlugin<R> {
    pub fn new(skills: Arc<dyn SkillSource>, code: CodeExecLoop<R>) -> SkillsInjectionPlugin<R> {
        SkillsInjectionPlugin { skills, code }
    }

    /// The skills a request names that the caller may use, with the entries of
    /// `container.skills[]` that are not the gateway's.
    async fn resolve(
        &self,
        who: &PrincipalSummary,
        listed: &[Value],
    ) -> Result<(Vec<SkillBundle>, Vec<Value>), SkillSourceError> {
        let mut bundles = Vec::new();
        let mut native = Vec::new();
        for entry in listed {
            let Some(id) = entry.get("skill_id").and_then(Value::as_str) else {
                continue;
            };
            if !id.starts_with(SKILL_ID_PREFIX) {
                native.push(entry.clone());
                continue;
            }
            match self.skills.load(who, id).await? {
                Some(bundle) => bundles.push(bundle),
                None => tracing::warn!(
                    event = "skill_skipped",
                    skill = id,
                    "the skill does not exist or is not the caller's"
                ),
            }
        }
        Ok((bundles, native))
    }

    async fn inject(&self, ctx: &mut CallContextView) -> PluginResult {
        let Some(listed) = ctx
            .request
            .pointer("/container/skills")
            .and_then(Value::as_array)
            .cloned()
        else {
            return Ok(PluginOutcome::CONTINUE);
        };
        let wire = Wire::of_request(&ctx.request);
        if wire == Wire::Responses {
            return Ok(PluginOutcome::CONTINUE);
        }
        if ctx.request.get("stream").and_then(Value::as_bool) == Some(true) {
            return Ok(PluginOutcome::reject(
                400,
                "skills_stream_unsupported".to_owned(),
                "skills run code and answer its calls on the whole response, so the request cannot be streamed".to_owned(),
                None,
            ));
        }
        let (bundles, native) = self
            .resolve(&ctx.principal, &listed)
            .await
            .map_err(|_| litellm_ports::plugin::PluginError::Unavailable)?;
        let Some(map) = ctx.request.as_object_mut() else {
            return Ok(PluginOutcome::CONTINUE);
        };
        if bundles.is_empty() && native.len() == listed.len() {
            return Ok(PluginOutcome::CONTINUE);
        }
        if native.is_empty() {
            map.remove("container");
        } else if let Some(container) = map.get_mut("container").and_then(Value::as_object_mut) {
            container.insert("skills".to_owned(), Value::Array(native));
        }
        let mut tools: Vec<Value> = bundles.iter().map(|b| skill_tool(wire, b)).collect();
        if bundles.iter().any(|b| !b.files.is_empty()) {
            tools.push(wire.tool());
        }
        if !tools.is_empty() {
            match map.get_mut("tools").and_then(Value::as_array_mut) {
                Some(existing) => existing.extend(tools),
                None => {
                    map.insert("tools".to_owned(), Value::Array(tools));
                }
            }
        }
        let text: Vec<&str> = bundles
            .iter()
            .filter_map(|b| b.content.as_deref())
            .collect();
        if !text.is_empty() {
            append_system(wire, &mut ctx.request, &text.join("\n\n"));
        }
        Ok(PluginOutcome::MODIFY)
    }

    async fn answer(&self, ctx: &CallContextView, out: &mut ResponseView) -> PluginResult {
        let skill_ids: Vec<String> = ctx
            .request
            .get("tools")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(tool_name)
            .filter(|name| name.starts_with(SKILL_ID_PREFIX))
            .map(str::to_owned)
            .collect();
        let offers_code = ctx
            .request
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| tools.iter().any(|t| tool_name(t) == Some(TOOL_NAME)));
        if skill_ids.is_empty() || !offers_code {
            return Ok(PluginOutcome::CONTINUE);
        }
        let mut files = Vec::new();
        for id in &skill_ids {
            let loaded = self
                .skills
                .load(&ctx.principal, id)
                .await
                .map_err(|_| litellm_ports::plugin::PluginError::Unavailable)?;
            if let Some(bundle) = loaded {
                files.extend(bundle.files.into_iter().map(|file| CodeExecFile {
                    path: format!("{MOUNT_ROOT}/{id}/{}", file.path),
                    content_b64: file.content_b64,
                }));
            }
        }
        match self.code.run(ctx, out.body.clone(), &files, None).await {
            Ok(done) => {
                let changed = done.executions > 0;
                out.body = done.body;
                Ok(if changed {
                    PluginOutcome::MODIFY
                } else {
                    PluginOutcome::CONTINUE
                })
            }
            Err(failure) => Ok(failure.reject()),
        }
    }
}

fn tool_name(tool: &Value) -> Option<&str> {
    tool.get("name")
        .or_else(|| tool.pointer("/function/name"))
        .and_then(Value::as_str)
}

/// One skill as a tool in the wire's own format.
fn skill_tool(wire: Wire, bundle: &SkillBundle) -> Value {
    let description = bundle
        .description
        .clone()
        .unwrap_or_else(|| bundle.title.clone());
    let schema = json!({ "type": "object", "properties": {} });
    match wire {
        Wire::Chat => json!({
            "type": "function",
            "function": { "name": bundle.id, "description": description, "parameters": schema },
        }),
        Wire::Messages | Wire::Responses => json!({
            "name": bundle.id, "description": description, "input_schema": schema,
        }),
    }
}

/// Puts `text` at the end of the system prompt: the top-level `system` of a Messages request, a
/// system message after the existing ones of a Chat request.
fn append_system(wire: Wire, request: &mut Value, text: &str) {
    match wire {
        Wire::Messages | Wire::Responses => {
            let Some(map) = request.as_object_mut() else {
                return;
            };
            let next = match map.remove("system") {
                None | Some(Value::Null) => Value::String(text.to_owned()),
                Some(Value::String(existing)) => Value::String(format!("{existing}\n\n{text}")),
                Some(Value::Array(mut blocks)) => {
                    blocks.push(json!({ "type": "text", "text": text }));
                    Value::Array(blocks)
                }
                Some(other) => other,
            };
            map.insert("system".to_owned(), next);
        }
        Wire::Chat => {
            let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) else {
                return;
            };
            let at = messages
                .iter()
                .rposition(|m| {
                    matches!(
                        m.get("role").and_then(Value::as_str),
                        Some("system" | "developer")
                    )
                })
                .map_or(0, |last| last + 1);
            messages.insert(at, json!({ "role": "system", "content": text }));
        }
    }
}

impl<R: CodeExecRunner> Plugin for SkillsInjectionPlugin<R> {
    fn id(&self) -> &str {
        PLUGIN_ID
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: true,
            post_call: true,
            ..HookSet::default()
        }
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(self.inject(ctx))
    }

    fn post_call<'a>(
        &'a self,
        ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(self.answer(ctx, out))
    }
}

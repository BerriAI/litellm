"""
OpenCode harness config: `opencode run --format json`, once per turn.

Every model call goes to one custom provider (`litellm`, `@ai-sdk/openai-compatible`,
bundled in the binary) whose baseURL is the per-session endpoint. The config travels in
OPENCODE_CONFIG_CONTENT, which opencode applies after global and project config, so a
repo's own opencode.json cannot redirect model calls. The token is never in argv or env:
the config references it with `{file:<private_dir>/token}`. XDG dirs point at a persisted
LiteLLM-owned root so the user's opencode config and auth are never read, and the session
DB outlives a session for resume. Verified against opencode 1.14.41.

opencode files each session under the folder it ran in and only streams a resumed session's
events from that folder, so resuming one filed elsewhere (by an older LiteLLM that left PWD
unset, or from another sandbox) hangs. The first turn after a resume runs `opencode export` in
the sandbox, and when the session is filed elsewhere it imports a copy under fresh ids, filed
under the sandbox folder, and continues the copy. Import overwrites the folder of a session id it
already has, so reusing the ids would break the original wherever it was saved. Before 1.15.6,
import files a session under the folder named in its JSON, so the copy names the sandbox folder.
A failed or timed-out export or import fails that turn instead of hanging, and the next turn
tries again. Verified against opencode 1.14.41, 1.15.5, 1.15.6 and 1.19.3.

OpenCode 2 has no --pure and runs a repo's .opencode/plugin/*.js at startup, so OpenCode2HarnessConfig
turns project config off instead. That also stops opencode reading the repo's AGENTS.md, so the one in
the sandbox folder is passed as an instructions file. Export and import moved under `opencode session`
with a new JSON shape. It lets tools leave the sandbox folder by default and adds tools that start sessions
in other folders, so read-only and edit allow a fixed list of tools instead. OpenCode names a file inside
the sandbox folder by its relative path, so the deny on absolute paths only stops edits outside it.
Verified against opencode 2.3.0, 2.4.3 and 2.6.7. Older 2.x is refused, because code run by its `execute`
tool can fetch URLs when webfetch is denied.
"""

from __future__ import annotations

import itertools
import json
import re
import secrets
import string
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from litellm.harness.errors import CapabilityUnsupported, HarnessError, HarnessInstallFailed, OptionsMismatch
from litellm.harness.options import OpenCodeOptions
from litellm.harness.types import (
    Capabilities,
    Event,
    Harness,
    PermissionMode,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from litellm.litellm_core_utils.core_helpers import iter_items
from litellm.llms.base_llm.harness.transformation import (
    BaseCLIHarnessConfig,
    HarnessSessionCopy,
    HarnessSessionSetup,
    HarnessTurnError,
    HarnessTurnRequest,
    HarnessTurnResponse,
    HarnessVersionRequest,
    event_list,
)
from litellm.llms.base_llm.harness.utils import (
    build_instructions,
    last_json_object,
    native_tool_names,
    normalize_tool_name,
    stderr_tail_text,
    turn_prompt,
)
from litellm.utils import ModelInfoLookupMiss, lookup_catalog_model_info

if TYPE_CHECKING:
    from litellm.harness.context import SessionContext

OPENCODE_BINARY: Final = "opencode"
OPENCODE_VERSION: Final = re.compile(r"\bv?(\d+)\.(\d+)\.\d+")
OPENCODE_2_MIN_VERSION: Final = (2, 3)
OPENCODE_PROVIDER_ID: Final = "litellm"
OPENCODE_PROVIDER_NPM: Final = "@ai-sdk/openai-compatible"
# A fixed title skips opencode's extra title-generation model call on the first turn.
OPENCODE_SESSION_TITLE: Final = "litellm-harness"
TOKEN_FILENAME: Final = "token"
RESUME_COPY_FILENAME: Final = "resume-session.json"
ID_ORDERED_PREFIX_LENGTH: Final = 16
ID_RANDOM_LENGTH: Final = 14
ID_RANDOM_ALPHABET: Final = string.ascii_letters + string.digits
INSTRUCTIONS_FILENAME: Final = "instructions.md"
PROJECT_INSTRUCTIONS_FILENAME: Final = "AGENTS.md"
XDG_DIRNAME: Final = "xdg"
VERSION_CHECK_DIRNAME: Final = "version-check"
XDG_SUBDIRS: Final = ("config", "data", "state", "cache")

# Env that keeps opencode off the network (except the endpoint) and away from ~/.claude.
OPENCODE_ISOLATION_ENV: Final[Mapping[str, str]] = MappingProxyType(
    {
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
        "OPENCODE_DISABLE_SHARE": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE": "1",
        "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
        # Blank (falsy to opencode) so an inherited value can't add config, auth or rules.
        "OPENCODE_CONFIG": "",
        "OPENCODE_CONFIG_DIR": "",
        "OPENCODE_PERMISSION": "",
        "OPENCODE_AUTH_CONTENT": "",
    }
)

# Both names, because opencode 2 reads the first one and falls back to the second only when it is unset.
OPENCODE_2_NO_PROJECT_CONFIG_ENV: Final[Mapping[str, str]] = MappingProxyType(
    {"OPENCODE_CONFIG_PROJECT_DISABLE": "1", "OPENCODE_DISABLE_PROJECT_CONFIG": "1"}
)

MANAGED_CONFIG_KEYS: Final = frozenset(
    {
        "provider",
        "model",
        "small_model",
        "permission",
        "tools",
        "enabled_providers",
        "disabled_providers",
        # plugins run arbitrary code as the host user; runs never load them
        "plugin",
    }
)
# opencode 2 names for the keys above. opencode 1 ignores or rejects them itself.
OPENCODE_2_MANAGED_CONFIG_KEYS: Final = MANAGED_CONFIG_KEYS | {"providers", "permissions", "policies", "plugins"}
AGENT_MANAGED_KEYS: Final = frozenset({"permission", "permissions", "tools", "model"})

# Later keys win in opencode, so disable_tools denies go last. `opencode run` auto-rejects
# anything left at "ask", so no mode leaves a tool on ask.
PERMISSION_RULES: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        "read-only": MappingProxyType({"edit": "deny", "bash": "deny", "webfetch": "deny"}),
        "edit": MappingProxyType({"edit": "allow", "bash": "deny", "webfetch": "allow"}),
        "full": MappingProxyType({"*": "allow"}),
    }
)

# The mode rules above go on top of these. `opencode run` rejects opencode's own ask for .env files, so they
# are denied here too.
OPENCODE_2_RESTRICTED_RULES: Final[Mapping[str, object]] = MappingProxyType(
    {
        "*": "deny",
        "read": {"*": "allow", "*.env": "deny", "*.env.*": "deny", "*.env.example": "allow"},
        **dict.fromkeys(("glob", "grep", "skill", "subagent", "todowrite", "websearch", "execute"), "allow"),
    }
)

# opencode gates write, edit and apply_patch with the single `edit` permission.
NORMALIZED_TO_NATIVE: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "read": ("read",),
        "write": ("edit",),
        "edit": ("edit",),
        "bash": ("bash",),
        "glob": ("glob",),
        "grep": ("grep",),
        "ls": ("list",),
        "web_search": ("webfetch", "websearch"),
    }
)

NATIVE_TO_NORMALIZED: Final[Mapping[str, str]] = MappingProxyType(
    {
        "read": "read",
        "write": "write",
        "edit": "edit",
        "multiedit": "edit",
        "patch": "edit",
        "apply_patch": "edit",
        "bash": "bash",
        "shell": "bash",
        "subagent": "task",
        "glob": "glob",
        "grep": "grep",
        "list": "ls",
        "webfetch": "web_search",
        "websearch": "web_search",
    }
)

OPENCODE_BUILTIN_TOOLS: Final = frozenset(
    {
        *NATIVE_TO_NORMALIZED,
        "task",
        "todowrite",
        "todoread",
        "execute",
        "skill",
        "invalid",
        "question",
        "lsp",
        "codesearch",
        "plan_enter",
        "plan_exit",
    }
)


@dataclass
class OpenCodeStreamState:
    """What the parser has learned from one `opencode run`."""

    session_id: str | None = None
    final_text: str = ""
    error: str | None = None
    step_texts: Sequence[str] = ()


class ExportedPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class ExportedMessageInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class ExportedMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    info: ExportedMessageInfo
    parts: tuple[ExportedPart, ...]


class ExportedSessionInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    directory: str


class ExportedSession(BaseModel):
    """The ids and folder of an `opencode export`; every other field is copied as is."""

    model_config = ConfigDict(frozen=True)

    info: ExportedSessionInfo
    messages: tuple[ExportedMessage, ...]

    @property
    def directory(self) -> str:
        return self.info.directory

    def ids(self) -> Iterator[str]:
        yield self.info.id
        for message in self.messages:
            yield message.info.id
            yield from (part.id for part in message.parts)


class ExportedLocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    directory: str


class ExportedSession2Info(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    location: ExportedLocation


class ExportedSession2(BaseModel):
    """The ids and folder of an opencode 2 `opencode session export`."""

    model_config = ConfigDict(frozen=True)

    info: ExportedSession2Info
    messages: tuple[ExportedMessageInfo, ...]

    @property
    def directory(self) -> str:
        return self.info.location.directory

    def ids(self) -> Iterator[str]:
        yield self.info.id
        yield from (message.id for message in self.messages)


EXPORT_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def fresh_id(old: str) -> str:
    """Keeps the type prefix and time-ordered part of an opencode id, so the copy sorts like the original."""
    suffix: Final = "".join(secrets.choice(ID_RANDOM_ALPHABET) for _ in range(ID_RANDOM_LENGTH))
    return f"{old[:ID_ORDERED_PREFIX_LENGTH]}{suffix}"


def with_id_fields_replaced(value: JsonValue, fresh: Mapping[str, str], key: str = "") -> JsonValue:
    match value:
        case str() if key == "id" or key.endswith("ID"):
            return fresh.get(value, value)
        case list():
            return [with_id_fields_replaced(item, fresh, key) for item in value]
        case dict():
            return {name: with_id_fields_replaced(item, fresh, name) for name, item in value.items()}
        case _:
            return value


def filed_under(exported: JsonValue, workdir: str) -> JsonValue:
    match exported:
        case {"info": {"directory": str()} as info}:
            return {**exported, "info": {**info, "directory": workdir}}
        case _:
            return exported


def session_copy(
    exported: str,
    path: str,
    workdir: str,
    shape: type[ExportedSession | ExportedSession2],
    import_command: Sequence[str],
) -> HarnessSessionCopy | None:
    """A copy of an exported session filed under workdir, or None when the session is already filed there."""
    try:
        raw: Final = EXPORT_JSON.validate_json(exported)
        session: Final = shape.model_validate(raw)
    except ValidationError as exc:
        raise HarnessError(f"opencode export did not print a session: {exc.errors()[0]['msg']}") from exc
    if session.directory == workdir:
        return None
    fresh: Final = MappingProxyType({old: fresh_id(old) for old in session.ids()})
    return HarnessSessionCopy(
        session_id=fresh[session.info.id],
        path=path,
        data=json.dumps(filed_under(with_id_fields_replaced(raw, fresh), workdir)).encode("utf-8"),
        import_command=(*import_command, path),
    )


def _as_dict(value: object) -> Mapping[str, object]:
    return value if isinstance(value, dict) else MappingProxyType({})


def _spread_items(value: object) -> Iterable[object]:
    try:
        return iter_items(value)
    except TypeError:
        raise TypeError(f"Value after * must be an iterable, not {type(value).__name__}") from None


def _tool_events(part: Mapping[str, object]) -> Sequence[Event]:
    native = str(part.get("tool") or "")
    call_id = str(part.get("callID") or part.get("id") or "")
    state = _as_dict(part.get("state"))
    tool_input = state.get("input")
    call = ToolCall(
        id=call_id,
        name=normalize_tool_name(native, NATIVE_TO_NORMALIZED),
        native_name=native,
        input=tool_input if isinstance(tool_input, dict) else MappingProxyType({"input": tool_input}),
        builtin=native in OPENCODE_BUILTIN_TOOLS,
    )
    if state.get("status") == "error":
        message = str(state.get("error") or state.get("output") or "tool failed")
        return event_list(call, ToolResult(id=call_id, output=message, is_error=True))
    output = state.get("output")
    text = output if isinstance(output, str) else json.dumps(output)
    # The `invalid` pseudo-tool is how opencode reports a call to an unavailable tool.
    return event_list(call, ToolResult(id=call_id, output=text, is_error=native == "invalid"))


def _error_message(error: object) -> str:
    if not isinstance(error, dict):
        return str(error or "opencode reported an error")
    fields: Final = _as_dict(error)
    message: Final = _as_dict(fields.get("data")).get("message") or fields.get("message") or fields.get("name")
    return str(message or "opencode reported an error")


def validate_user_config(config: Mapping[str, object], managed_keys: Set[str] = MANAGED_CONFIG_KEYS) -> None:
    """Reject OpenCodeOptions.config keys LiteLLM manages (or that bypass permissions)."""
    for key in config:
        if key in managed_keys:
            raise OptionsMismatch(
                f"OpenCodeOptions.config[{key!r}] is managed by LiteLLM; use the matching "
                "agent() argument (model=, permissions=, disable_tools=) instead"
            )
    for section in ("agent", "agents", "mode"):
        entries = config.get(section)
        if entries is None:
            continue
        if not isinstance(entries, Mapping):
            raise OptionsMismatch(f"OpenCodeOptions.config[{section!r}] must be a mapping")
        for name, agent in entries.items():
            managed = AGENT_MANAGED_KEYS & frozenset(agent or ())
            if managed:
                raise OptionsMismatch(
                    f"OpenCodeOptions.config[{section!r}][{name!r}] sets {sorted(managed)}, "
                    "which LiteLLM manages; use permissions=/disable_tools=/model= instead"
                )


def permission_rules(permissions: PermissionMode, disable_tools: Sequence[str]) -> Mapping[str, str]:
    """opencode `permission` config for a mode plus denies for disable_tools."""
    if permissions not in PERMISSION_RULES:
        raise CapabilityUnsupported(
            f"Harness.OPENCODE does not support permissions={permissions!r} (supported: {sorted(PERMISSION_RULES)})"
        )
    denied: Final = native_tool_names(disable_tools, NORMALIZED_TO_NATIVE)
    # Denies go last (later keys win in opencode), so drop them from the mode rules first.
    kept: Final = ((key, value) for key, value in PERMISSION_RULES[permissions].items() if key not in denied)
    rules: Final = itertools.chain(kept, ((native, "deny") for native in denied))
    return dict(rules)  # mutable-ok: opencode config JSON


def mcp_server_names(config: Mapping[str, object]) -> Iterator[str]:
    """Configured MCP servers, as opencode 2 spells them in tool names."""
    servers: Final = _as_dict(config.get("mcp"))
    for name in itertools.chain(servers, _as_dict(servers.get("servers"))):
        yield re.sub(r"[^a-zA-Z0-9_-]", "_", str(name))


def xdg_env(root: str) -> Mapping[str, str]:
    return MappingProxyType({f"XDG_{sub.upper()}_HOME": f"{root}/{sub}" for sub in XDG_SUBDIRS})


def takes_images(model: str, through_gateway: bool) -> bool:
    """Whether opencode is told the model takes images. It swaps every image for a note that the model cannot read
    it otherwise, so only a model LiteLLM's model map lists without vision is left that way. The map is read without
    asking the provider, and a gateway model group is looked up as litellm_proxy, the way the SDK prices it."""
    info: Final = lookup_catalog_model_info(model, "litellm_proxy" if through_gateway else None)
    return isinstance(info, ModelInfoLookupMiss) or info.get("supports_vision") is True


def build_opencode_config(
    *,
    model: str,
    images: bool,
    base_url: str,
    token_path: str,
    permission: Mapping[str, object],
    user_config: Mapping[str, object] | None = None,
    instructions_paths: Sequence[str] = (),
    skills_path: str | None = None,
) -> Mapping[str, object]:
    """The full opencode config: user config underneath, LiteLLM-managed keys on top."""
    user: Final = user_config or MappingProxyType({})
    validate_user_config(user)
    qualified = f"{OPENCODE_PROVIDER_ID}/{model}"
    instructions: Final = [
        *_spread_items(user.get("instructions") or ()),
        *instructions_paths,
    ]  # mutable-ok: opencode config JSON
    user_skills = _as_dict(user.get("skills"))
    extra_skills: Final = (skills_path,) if skills_path else ()
    skill_paths: Final = [
        *_spread_items(user_skills.get("paths") or ()),
        *extra_skills,
    ]  # mutable-ok: opencode config JSON
    options: Final = {"baseURL": base_url, "apiKey": "{file:" + token_path + "}"}  # mutable-ok: opencode config JSON
    image_input: Final = {"input": ("text", "image"), "output": ("text",)}
    models: Final[dict[str, Mapping[str, object]]] = {  # mutable-ok: opencode config JSON
        model: {"attachment": True, "modalities": image_input} if images else {}
    }
    provider: Final = {  # mutable-ok: opencode config JSON
        "npm": OPENCODE_PROVIDER_NPM,
        "name": "LiteLLM",
        "options": options,
        "models": models,
    }
    managed: Final = {  # mutable-ok: opencode config JSON
        "provider": {OPENCODE_PROVIDER_ID: provider},  # mutable-ok: opencode config JSON
        "enabled_providers": [OPENCODE_PROVIDER_ID],  # mutable-ok: opencode config JSON
        "model": qualified,
        "small_model": qualified,
        "permission": permission,
        "autoupdate": False,
        "share": "disabled",
    }
    skills: Final = {**user_skills, "paths": skill_paths}  # mutable-ok: opencode config JSON
    optional: Final = (("instructions", instructions), ("skills", skills if skill_paths else None))
    present: Final = ((key, value) for key, value in optional if value)
    return {**user, **managed, **dict(present)}  # mutable-ok: opencode config JSON


class OpenCodeHarnessConfig(BaseCLIHarnessConfig[OpenCodeOptions, OpenCodeStreamState]):
    harness = Harness.OPENCODE
    options_type = OpenCodeOptions
    capabilities = Capabilities(
        structured_output=True,
        tool_approval=False,
        tool_filtering=True,
        history=False,
        custom_tools=False,
        skills=True,
        resume=True,
        permission_modes=frozenset({"read-only", "edit", "full"}),
    )

    # Never load plugins. A repo's .opencode/plugin/*.js would otherwise run as the host user at
    # startup, before any tool permission applies.
    run_isolation_args: ClassVar[Sequence[str]] = ("--pure",)
    saved_sessions_dirname: ClassVar[str] = "opencode"

    def get_binary(self) -> str:
        return OPENCODE_BINARY

    def get_version_request(self, ctx: SessionContext, private_dir: str) -> HarnessVersionRequest:
        # Even --version creates opencode's folders, so keep them out of the user's home and the session's own.
        env: Final = MappingProxyType(
            {**self.get_options(ctx).env, **xdg_env(f"{private_dir}/{VERSION_CHECK_DIRNAME}")}
        )
        return HarnessVersionRequest(argv=(OPENCODE_BINARY, "--version"), env=env)

    def for_version(self, version_output: str) -> BaseCLIHarnessConfig[OpenCodeOptions, OpenCodeStreamState]:
        found: Final = OPENCODE_VERSION.search(version_output)
        if found is None or int(found[1]) < 2:
            return OpenCodeHarnessConfig()
        if (int(found[1]), int(found[2])) < OPENCODE_2_MIN_VERSION:
            raise HarnessInstallFailed(f"opencode {found[0]} is not supported. Upgrade to opencode 2.3.0 or later")
        return OpenCode2HarnessConfig()

    def get_install_hint(self) -> str:
        return "npm install -g opencode-ai (or brew install sst/tap/opencode)"

    def get_project_instructions_paths(self, workdir: str) -> Sequence[str]:
        """Repo instructions files opencode has to be told about because it does not find them itself."""
        return ()

    def get_permission_rules(self, ctx: SessionContext, private_dir: str) -> Mapping[str, object]:
        return permission_rules(ctx.permissions, ctx.disable_tools)

    def validate_environment(self, ctx: SessionContext) -> None:
        options: OpenCodeOptions = self.get_options(ctx)
        validate_user_config(options.config)

    def transform_session_setup(self, ctx: SessionContext, private_dir: str) -> HarnessSessionSetup:
        if ctx.endpoint is None:
            raise HarnessError("OpenCode needs the session model endpoint")
        model = ctx.model or ctx.endpoint.model
        if not model:
            raise ValueError("Harness.OPENCODE needs model= (a gateway model group or litellm model)")
        options: OpenCodeOptions = self.get_options(ctx)
        instructions = build_instructions(ctx)
        token: Final = ctx.endpoint.token.encode("utf-8")
        files: Final = (
            MappingProxyType({TOKEN_FILENAME: token, INSTRUCTIONS_FILENAME: instructions.encode("utf-8")})
            if instructions is not None
            else MappingProxyType({TOKEN_FILENAME: token})
        )
        config = build_opencode_config(
            model=model,
            images=takes_images(model, through_gateway=ctx.gateway is not None),
            base_url=ctx.sandbox.host_url(ctx.endpoint.port).rstrip("/") + "/v1",
            token_path=f"{private_dir}/{TOKEN_FILENAME}",
            permission=self.get_permission_rules(ctx, private_dir),
            user_config=options.config,
            instructions_paths=(
                *self.get_project_instructions_paths(ctx.sandbox.workdir),
                *((f"{private_dir}/{INSTRUCTIONS_FILENAME}",) if instructions is not None else ()),
            ),
            skills_path=f"{private_dir}/skills" if ctx.skills else None,
        )
        return HarnessSessionSetup(
            files=files,
            persisted_dirs=((XDG_DIRNAME, self.saved_sessions_dirname),),
            skills_dir="skills",
            env=MappingProxyType(
                {
                    **OPENCODE_ISOLATION_ENV,
                    **options.env,
                    **xdg_env(f"{private_dir}/{XDG_DIRNAME}"),
                    "OPENCODE_CONFIG_CONTENT": json.dumps(config),
                }
            ),
        )

    def transform_turn_request(
        self,
        ctx: SessionContext,
        setup: HarnessSessionSetup,
        private_dir: str,
        prompt: str,
        native_session_id: str | None,
    ) -> HarnessTurnRequest:
        options: OpenCodeOptions = self.get_options(ctx)
        model = ctx.model or (ctx.endpoint.model if ctx.endpoint else None)
        argv: Final = (
            OPENCODE_BINARY,
            "run",
            *self.run_isolation_args,
            "--format",
            "json",
            "--thinking",
            "-m",
            f"{OPENCODE_PROVIDER_ID}/{model}",
            *(("--agent", options.agent) if options.agent else ()),
            *(("--session", native_session_id) if native_session_id else ("--title", OPENCODE_SESSION_TITLE)),
        )
        # The prompt goes on stdin; opencode appends non-TTY stdin to the message.
        return HarnessTurnRequest(argv=argv, env=setup.env, stdin=turn_prompt(ctx, prompt), cwd=ctx.sandbox.workdir)

    def transform_resume_export_command(self, native_session_id: str) -> Sequence[str]:
        return (OPENCODE_BINARY, "--pure", "export", native_session_id)

    def transform_resume_copy(self, exported: str, private_dir: str, workdir: str) -> HarnessSessionCopy | None:
        return session_copy(
            exported,
            f"{private_dir}/{RESUME_COPY_FILENAME}",
            workdir,
            ExportedSession,
            (OPENCODE_BINARY, "--pure", "import"),
        )

    def create_stream_state(self) -> OpenCodeStreamState:
        return OpenCodeStreamState()

    def transform_stream_line(self, line: Mapping[str, object], state: OpenCodeStreamState) -> Sequence[Event]:
        """step_finish token counts are ignored on purpose: the session endpoint accounts usage."""
        session_id = line.get("sessionID")
        if session_id and state.session_id is None:
            state.session_id = str(session_id)
        event_type = line.get("type")
        part = _as_dict(line.get("part"))
        if event_type == "step_start":
            state.step_texts = ()
            return event_list()
        if event_type == "text":
            text = str(part.get("text") or "")
            if not text:
                return event_list()
            state.step_texts = (*state.step_texts, text)
            state.final_text = "\n\n".join(state.step_texts)
            return event_list(Text(delta=text))
        if event_type == "reasoning":
            text = str(part.get("text") or "")
            return event_list(Reasoning(delta=text)) if text else event_list()
        if event_type == "tool_use":
            return _tool_events(part)
        if event_type == "error":
            message = _error_message(line.get("error"))
            state.error = f"{state.error}\n{message}" if state.error else message
        return event_list()

    def get_native_session_id(self, state: OpenCodeStreamState) -> str | None:
        return state.session_id

    def transform_turn_response(
        self,
        ctx: SessionContext,
        state: OpenCodeStreamState,
        exit_code: int,
        stderr_tail: Sequence[str],
    ) -> HarnessTurnResponse:
        # opencode exits 0 after an `error` event, so check state first.
        if state.error:
            raise HarnessTurnError(f"opencode turn failed: {state.error}")
        if exit_code != 0:
            raise HarnessTurnError(
                f"opencode exited with code {exit_code}: {stderr_tail_text(stderr_tail) or 'no output'}"
            )
        output_json = last_json_object(state.final_text) if ctx.output is not None else None
        return HarnessTurnResponse(final_text=state.final_text, output_json=output_json)


class OpenCode2HarnessConfig(OpenCodeHarnessConfig):
    # Without --standalone opencode 2 can hand the turn to a background server started with another config.
    run_isolation_args = ("--standalone",)
    # opencode 1 cannot open a database that opencode 2 created.
    saved_sessions_dirname = "opencode2"

    def get_project_instructions_paths(self, workdir: str) -> Sequence[str]:
        return (f"{workdir.rstrip('/')}/{PROJECT_INSTRUCTIONS_FILENAME}",)

    def get_permission_rules(self, ctx: SessionContext, private_dir: str) -> Mapping[str, object]:
        mode_rules: Final = permission_rules(ctx.permissions, ())
        config: Final = self.get_options(ctx).config
        # `opencode run` cancels every question and tells the model to carry on without an answer. With no web search
        # provider configured, opencode 2 asks the user to pick one, and the turn fails.
        unusable: Final = ("question",) if config.get("websearch") else ("question", "websearch")
        denied: Final = dict.fromkeys((*native_tool_names(ctx.disable_tools, NORMALIZED_TO_NATIVE), *unusable), "deny")
        if ctx.permissions == "full":
            return {**mode_rules, **denied}
        readable: Final = (f"{private_dir}/skills/*", f"{private_dir}/{XDG_DIRNAME}/data/opencode/tool-output/*")
        rules: Final = {
            **OPENCODE_2_RESTRICTED_RULES,
            **{f"{server}_*": "allow" for server in mcp_server_names(config)},
            **mode_rules,
            "edit": {"*": mode_rules["edit"], "/*": "deny"},
            "external_directory": dict.fromkeys(readable, "allow"),
        }
        return {**{action: rule for action, rule in rules.items() if action not in denied}, **denied}

    def transform_session_setup(self, ctx: SessionContext, private_dir: str) -> HarnessSessionSetup:
        validate_user_config(self.get_options(ctx).config, OPENCODE_2_MANAGED_CONFIG_KEYS)
        setup: Final = super().transform_session_setup(ctx, private_dir)
        return replace(setup, env=MappingProxyType({**setup.env, **OPENCODE_2_NO_PROJECT_CONFIG_ENV}))

    def transform_resume_export_command(self, native_session_id: str) -> Sequence[str]:
        return (OPENCODE_BINARY, "session", "export", "--standalone", native_session_id)

    def transform_resume_copy(self, exported: str, private_dir: str, workdir: str) -> HarnessSessionCopy | None:
        return session_copy(
            exported,
            f"{private_dir}/{RESUME_COPY_FILENAME}",
            workdir,
            ExportedSession2,
            (OPENCODE_BINARY, "session", "import", "--standalone", "--directory", workdir),
        )

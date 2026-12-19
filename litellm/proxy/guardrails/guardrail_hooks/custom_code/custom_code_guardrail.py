"""
Custom code guardrail for LiteLLM.

This module provides a guardrail that executes user-defined Python-like code
to implement custom guardrail logic. The code runs in a sandboxed environment
with access to LiteLLM-provided primitives for common guardrail operations.

Example custom code (sync):

    def apply_guardrail(inputs, request_data, input_type):
        '''Block messages containing SSNs'''
        for text in inputs["texts"]:
            if regex_match(text, r"\\d{3}-\\d{2}-\\d{4}"):
                return block("Social Security Number detected")
        return allow()

Example custom code (async with HTTP):

    async def apply_guardrail(inputs, request_data, input_type):
        '''Call external moderation API'''
        for text in inputs["texts"]:
            response = await http_post(
                "https://api.example.com/moderate",
                body={"text": text}
            )
            if response["success"] and response["body"].get("flagged"):
                return block("Content flagged by moderation API")
        return allow()

Example: block when response rejects the user (input_type response only):

    Use RESPONSE_REJECTION_GUARDRAIL_CODE from .response_rejection_code — it
    checks response texts for phrases like "That's not something I can help with"
    and returns block() so the guardrail raises a block error.
"""

import ast
import asyncio
import datetime
import enum
import functools
import inspect
import operator
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Optional,
    TypeAlias,
    cast,  # noqa: TID251  # typed views of exact built-in containers
)

from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing_extensions import TypedDict, Unpack

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel
from litellm.types.utils import GenericGuardrailAPIInputs

from .bounded_execution import (
    ExecutionTimeoutError,
    await_with_timeout,
    call_off_loop_with_timeout,
    call_with_timeout,
)
from .sandbox import build_sandbox_globals, compile_sandboxed

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

DEFAULT_EXECUTION_TIMEOUT_SECONDS: Final = 30.0
_PLAIN_SCALARS: Final = (str, int, float, bool, type(None))
_NON_PLAIN: Final = object()
_RAW_DICT_ITEMS: Final = cast(  # cast-ok: unbound dict.items reads built-in dict storage without subclass hooks
    Callable[[dict[object, object]], Iterable[tuple[object, object]]],
    dict.items,
)


def _plain_datetime(value: datetime.datetime) -> object:
    tz: Final = value.tzinfo
    if tz is None or type(tz) is datetime.timezone:
        return value
    try:
        offset: Final = value.utcoffset()
    except Exception:
        return _NON_PLAIN
    if type(offset) is not datetime.timedelta:
        return _NON_PLAIN
    try:
        plain_tz: Final = datetime.timezone(offset)
    except ValueError:
        return _NON_PLAIN
    return datetime.datetime(
        value.year,
        value.month,
        value.day,
        value.hour,
        value.minute,
        value.second,
        value.microsecond,
        tzinfo=plain_tz,
        fold=value.fold,
    )


def _plain_scalar(value: object) -> object:
    if type(value) in _PLAIN_SCALARS:
        return value
    if type(value) is datetime.datetime:
        return _plain_datetime(value)
    if isinstance(value, enum.Enum):
        enum_value: Final[object] = value.value  # pyright: ignore[reportAny]  # typeshed types Enum.value as Any
        if type(enum_value) in _PLAIN_SCALARS:
            return enum_value
        if type(enum_value) is datetime.datetime:
            return _plain_datetime(enum_value)
    return _NON_PLAIN


_CopyFrame: TypeAlias = tuple[Literal["copy"], object, Callable[[object], None]]
_DictFrame: TypeAlias = tuple[Literal["dict"], int, dict[object, object], bool, Callable[[object], None]]
_ListFrame: TypeAlias = tuple[Literal["list"], int, list[object], Callable[[object], None]]
_StackFrame: TypeAlias = _CopyFrame | _DictFrame | _ListFrame


def _copy_plain_value(
    root: object,
    *,
    dump_models: bool = False,
    pairs: list[tuple[object, object]] | None = None,  # mutable-ok: collects (source, copy) container pairs
) -> object:
    memo: Final[dict[int, object]] = {}  # mutable-ok: tracks copied containers for cycle/DAG preservation
    root_box: Final[list[object]] = []  # mutable-ok: receives the copied root value from the iterative stack
    stack: Final[list[_StackFrame]] = [  # mutable-ok: explicit iterative traversal stack (avoids recursion)
        ("copy", root, root_box.append)
    ]
    dumped_models: Final = list[object]()
    recorded: Final = list[tuple[object, object]]() if pairs is None else pairs

    while stack:
        frame = stack.pop()
        if frame[0] == "dict":
            _, identity, fields, had_fields, store = frame
            for key in tuple(key for key, value in fields.items() if key is _NON_PLAIN or value is _NON_PLAIN):
                del fields[key]
            memo[identity] = fields if fields or not had_fields else _NON_PLAIN
            store(memo[identity])
            continue
        if frame[0] == "list":
            _, identity, elements, store = frame
            invalid = any(element is _NON_PLAIN for element in elements)
            if invalid:
                elements.clear()
            memo[identity] = _NON_PLAIN if invalid else elements
            store(memo[identity])
            continue

        _, item, store = frame
        plain_scalar = _plain_scalar(item)
        if plain_scalar is not _NON_PLAIN:
            store(plain_scalar)
            continue
        identity = id(item)
        if identity in memo:
            store(memo[identity])
            continue
        if dump_models and isinstance(item, BaseModel):
            try:
                dumped = item.model_dump()
                dumped_models.append(dumped)
                stack.append(("copy", dumped, store))
            except ValueError:
                store(_NON_PLAIN)
            continue
        if isinstance(item, dict):
            copied_dict: dict[object, object] = {}  # mutable-ok: populated before returning so cycles resolve
            memo[identity] = copied_dict
            source = cast(dict[object, object], item)  # cast-ok: isinstance checked, entries remain opaque
            recorded.append((source, copied_dict))
            raw_items = tuple(_RAW_DICT_ITEMS(source))
            validated_pairs = tuple((_plain_scalar(key), value) for key, value in raw_items)
            stack.append(("dict", identity, copied_dict, bool(raw_items), store))
            for plain_key, member_value in reversed(validated_pairs):
                stack.append(("copy", member_value, functools.partial(operator.setitem, copied_dict, plain_key)))
            continue
        if type(item) in (list, tuple):
            copied_list: list[object] = []  # mutable-ok: populated before returning so cycles resolve
            memo[identity] = copied_list
            recorded.append((item, copied_list))
            stack.append(("list", identity, copied_list, store))
            for child in reversed(cast(Sequence[object], item)):  # cast-ok: narrowed from object by exact type check
                stack.append(("copy", child, copied_list.append))
            continue
        store(_NON_PLAIN)

    return root_box[0] if root_box else _NON_PLAIN


def _copy_plain_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    entries: Final = ((key, value) for key, value in fields.items() if type(key) is str)
    copied_entries: Final = ((key, _copy_plain_value(value)) for key, value in entries)
    return {key: value for key, value in copied_entries if value is not _NON_PLAIN}


def _metadata_bucket(request_data: Mapping[str, object], key: str) -> Mapping[str, object]:
    bucket: Final = request_data.get(key)
    if isinstance(bucket, Mapping):
        return cast(Mapping[str, object], bucket)  # cast-ok: narrowed from object by isinstance(Mapping)
    return {}


def _same_plain_value(before: object, after: object) -> bool:
    pending: Final = [(before, after)]
    seen: Final = set[tuple[int, int]]()
    while pending:
        left, right = pending.pop()
        if left is right or (id(left), id(right)) in seen:
            continue
        if type(left) is not type(right):
            return False
        seen.add((id(left), id(right)))
        if type(left) in (list, dict):
            first, second = cast(Collection[object], left), cast(Collection[object], right)  # cast-ok: type checked
            if len(first) != len(second):
                return False
            pending.extend(zip(first, second))
            if type(left) is dict:
                dictionaries = (cast(dict[object, object], left), cast(dict[object, object], right))  # cast-ok: dicts
                pending.extend(zip(*(mapping.values() for mapping in dictionaries)))
        elif left != right:
            return False
    return True


def _nests(original: object, old: object, new: object) -> bool:
    return type(original) in (dict, list) and type(original) is type(old) is type(new)


def _containers(root: object) -> Mapping[int, object]:
    found: Final[dict[int, object]] = {}  # mutable-ok: holds each container so its id stays unique
    pending: Final = [root]
    while pending:
        item = pending.pop()
        identity = id(item)
        if identity in found or not isinstance(item, (dict, list)):
            continue
        if isinstance(item, dict):
            mapping = cast(Mapping[object, object], item)  # cast-ok: dict with opaque entries
            found[identity] = mapping
            pending.extend(mapping.values())
        else:
            items = cast(Sequence[object], item)  # cast-ok: list with opaque elements
            found[identity] = items
            pending.extend(items)
    return found


def _resolve(new_value: object, old_value: object, current: object, origins: Mapping[int, object]) -> object:
    if id(new_value) in origins:
        return origins[id(new_value)]
    if old_value is not _NON_PLAIN and _same_plain_value(old_value, new_value):
        return current
    return new_value


def _write_back(root: object, origins: Mapping[int, object], snapshots: Mapping[int, object]) -> None:
    pending: Final = [root]
    seen: Final = set[int]()
    while pending:
        new = pending.pop()
        original, old = origins.get(id(new)), snapshots.get(id(new))
        if id(new) in seen or not _nests(original, old, new):
            continue
        seen.add(id(new))
        if isinstance(original, list) and isinstance(old, list) and isinstance(new, list):
            items = cast(Sequence[object], new)  # cast-ok: list contents stay opaque
            previous = cast(Sequence[object], old)  # cast-ok: list contents stay opaque
            source = cast(Sequence[object], original)  # cast-ok: list contents stay opaque
            pending.extend(value for value in items if id(value) in origins)
            slots = zip(items, [*previous, *[_NON_PLAIN] * len(items)], [*source, *[_NON_PLAIN] * len(items)])
            resolved = [_resolve(value, was, current, origins) for value, was, current in slots]
            if len(resolved) != len(source) or any(a is not b for a, b in zip(resolved, source)):
                original[:] = resolved
        elif isinstance(original, dict) and isinstance(old, dict) and isinstance(new, dict):
            updated = cast(Mapping[object, object], new)  # cast-ok: dict keys and values stay opaque
            snapshot = cast(Mapping[object, object], old)  # cast-ok: dict keys and values stay opaque
            destination = cast(dict[object, object], original)  # cast-ok: dict with opaque entries
            pending.extend(value for value in updated.values() if id(value) in origins)
            for key in snapshot.keys() - updated.keys():
                destination.pop(key, None)
            for key, value in updated.items():
                target = _resolve(value, snapshot.get(key, _NON_PLAIN), destination.get(key, _NON_PLAIN), origins)
                if destination.get(key, _NON_PLAIN) is not target:
                    destination[key] = target


class CustomCodeGuardrailError(Exception):
    """Raised when custom code guardrail execution fails."""

    def __init__(self, message: str, details: Mapping[str, object] | None = None) -> None:
        super().__init__(message)
        self.details: Mapping[str, object] = details or {}


class CustomCodeCompilationError(CustomCodeGuardrailError):
    """Raised when custom code fails to compile. Deliberately not a ValueError: a config-file guardrail whose
    code does not compile must stop startup instead of being skipped, so the guardrail endpoints catch it by name."""


class CustomCodeExecutionError(CustomCodeGuardrailError):
    """Raised when custom code fails during execution."""


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options this guardrail forwards untouched to CustomGuardrail."""


class CustomCodeGuardrailConfigModel(GuardrailConfigModel):
    """Configuration parameters for the custom code guardrail."""

    custom_code: str
    """The Python-like code containing the apply_guardrail function."""

    timeout: float | None = Field(
        default=DEFAULT_EXECUTION_TIMEOUT_SECONDS,
        gt=0.0,
        description=(
            "Wall-clock limit in seconds for one run of apply_guardrail, module-level code included. "
            "A run that exceeds it fails the request instead of stalling the proxy."
        ),
    )

    full_request_metadata: bool = Field(
        default=False,
        description=(
            "When true, apply_guardrail receives the request metadata as the proxy merged it, "
            "rather than a plain-data copy. Off by default."
        ),
    )


class CustomCodeGuardrail(CustomGuardrail):
    """
    Guardrail that executes user-defined Python-like code.

    The code runs in a sandboxed environment that provides:
    - Access to LiteLLM primitives (regex_match, json_parse, etc.)
    - No file I/O; network access only through `http_get`/`http_post`/`http_request`, which refuse
      private, link-local and loopback destinations unless the host is allowlisted
    - No imports allowed

    Users write an `apply_guardrail(inputs, request_data, input_type)` function
    that returns one of:
    - allow() - let the request/response through
    - block(reason) - reject with a message
    - flag(reason) - let it through but log a non-blocking violation
    - modify(texts=...) - transform the content

    Example:
        def apply_guardrail(inputs, request_data, input_type):
            for text in inputs["texts"]:
                if regex_match(text, r"password"):
                    return block("Sensitive content detected")
            return allow()
    """

    def __init__(
        self,
        custom_code: str,
        guardrail_name: str | None = "custom_code",
        execution_timeout: float | None = None,
        full_request_metadata: bool = False,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        """
        Initialize the custom code guardrail.

        Args:
            custom_code: The source code containing apply_guardrail function
            guardrail_name: Name of this guardrail instance
            execution_timeout: Wall-clock budget in seconds for one run of the code
            full_request_metadata: Include the full request metadata in the guardrail input.
            **kwargs: Additional arguments passed to CustomGuardrail
        """
        if execution_timeout is not None and not execution_timeout > 0:
            raise ValueError(f"execution_timeout must be positive, got {execution_timeout}")
        self.custom_code: str = custom_code
        self.execution_timeout: float = (
            DEFAULT_EXECUTION_TIMEOUT_SECONDS if execution_timeout is None else execution_timeout
        )
        self.full_request_metadata: bool = full_request_metadata
        self._compiled_function: Callable[..., object] | None = None
        self._compile_lock = threading.Lock()
        self._compile_error: str | None = None

        super().__init__(
            guardrail_name=guardrail_name,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            **kwargs,
        )

        # Compile the code on initialization
        self._compile_custom_code()

    @staticmethod
    def get_config_model() -> type[CustomCodeGuardrailConfigModel] | None:
        """Returns the config model for the UI."""
        return CustomCodeGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
            GuardrailEventHooks.post_mcp_call,
            GuardrailEventHooks.logging_only,
        ]

    def _do_compile(self) -> None:
        """Internal compilation method without lock. Expected to run inside _compile_lock."""
        exec_globals: Final = build_sandbox_globals()
        tree: Final = ast.parse(self.custom_code, filename="<guardrail>", mode="exec")
        has_removed_auth_ref: Final = any(
            isinstance(node, ast.Constant) and node.value == "user_api_key_auth" for node in ast.walk(tree)
        )
        compiled: Final = compile_sandboxed(tree)

        def load_module() -> None:
            exec(compiled, exec_globals)  # noqa: S102

        call_with_timeout(load_module, self.execution_timeout, label=f"{self.guardrail_name}:load")

        if "apply_guardrail" not in exec_globals:
            raise CustomCodeCompilationError(
                "Custom code must define an 'apply_guardrail' function. "
                "Expected signature: apply_guardrail(inputs, request_data, input_type)"
            )

        apply_fn: Final = exec_globals["apply_guardrail"]
        if not callable(apply_fn):
            raise CustomCodeCompilationError("'apply_guardrail' must be a callable function")

        self._compiled_function = apply_fn
        if has_removed_auth_ref:
            verbose_proxy_logger.warning(
                "Custom code guardrail '%s' references 'user_api_key_auth', which is no longer "
                "passed in request_data['metadata']. Use request_data['user_id'], 'team_id', "
                "'end_user_id', or flat metadata['user_api_key_*'] keys instead.",
                self.guardrail_name,
            )

    def _compile_custom_code(self) -> None:
        """
        Compile the custom code and extract the apply_guardrail function.

        The code runs in a sandboxed environment with only the allowed primitives.
        """
        with self._compile_lock:
            if self._compiled_function is not None:
                return

            try:
                self._do_compile()
                verbose_proxy_logger.debug("Custom code guardrail '%s' compiled successfully", self.guardrail_name)

            except SyntaxError as e:
                self._compile_error = f"Syntax error in custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e
            except CustomCodeCompilationError:
                raise
            except Exception as e:
                self._compile_error = f"Failed to compile custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e

    def scans_each_text_separately(self) -> bool:
        return False

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Apply the custom code guardrail to the inputs.

        This method calls the user-defined apply_guardrail function and
        processes its result to determine the appropriate action.

        The user-defined function can be either sync or async:
        - Sync: def apply_guardrail(inputs, request_data, input_type): ...
        - Async: async def apply_guardrail(inputs, request_data, input_type): ...

        Async functions are recommended when using http_request, http_get, or
        http_post primitives to avoid blocking the event loop.

        Args:
            inputs: Dictionary containing texts, images, tool_calls
            request_data: The original request data with metadata
            input_type: "request" for pre-call, "response" for post-call
            logging_obj: Optional logging object

        Returns:
            GenericGuardrailAPIInputs - possibly modified

        Raises:
            HTTPException: If content is blocked
            CustomCodeExecutionError: If execution fails
        """
        if self._compiled_function is None:
            if self._compile_error:
                raise CustomCodeExecutionError(f"Custom code guardrail not compiled: {self._compile_error}")
            raise CustomCodeExecutionError("Custom code guardrail not compiled")

        start_time: Final = time.time()
        try:
            resolved_result: Final = await self._call_compiled(
                self._compiled_function, inputs, request_data, input_type
            )
            return self._process_result(
                result=resolved_result,
                inputs=inputs,
                request_data=request_data,
                input_type=input_type,
                start_time=start_time,
            )

        except HTTPException:
            # Re-raise HTTP exceptions (from block action)
            raise
        except ModifyResponseException:
            # Pre-call block uses passthrough; must not wrap as execution error (500)
            raise
        except ExecutionTimeoutError:
            verbose_proxy_logger.error(
                "Custom code guardrail '%s' exceeded its %gs execution timeout",
                self.guardrail_name,
                self.execution_timeout,
            )
            raise CustomCodeExecutionError(
                f"Custom code guardrail '{self.guardrail_name}' exceeded its "
                f"{self.execution_timeout:g}s execution timeout",
                details=MappingProxyType(
                    {"guardrail_name": self.guardrail_name, "input_type": input_type, "timeout": self.execution_timeout}
                ),
            ) from None
        except Exception as e:
            verbose_proxy_logger.error("Custom code guardrail '%s' execution error: %s", self.guardrail_name, e)
            raise CustomCodeExecutionError(
                f"Custom code guardrail execution failed: {e}",
                details={
                    "guardrail_name": self.guardrail_name,
                    "input_type": input_type,
                },
            ) from e

    async def _call_compiled(
        self,
        compiled_function: Callable[..., object],
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
    ) -> object:
        """Run the user's function on plain copies of its arguments, then apply its in-place edits to ``inputs``."""
        copied: Final = list[tuple[object, object]]()
        arguments: Final = self._plain_arguments(inputs, request_data, input_type, copied)
        snapshot: Final = list[tuple[object, object]]()
        _copy_plain_value(arguments[0], pairs=snapshot)
        caller: Final = _containers(inputs)
        origins: Final = {id(copy): item for item, copy in copied if id(item) in caller}
        result: Final = await self._run_compiled(compiled_function, *arguments)
        _write_back(arguments[0], origins, {id(plain): copy for plain, copy in snapshot})
        return result

    def _plain_arguments(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        pairs: list[tuple[object, object]] | None = None,  # mutable-ok: collects (source, copy) container pairs
    ) -> tuple[Mapping[str, object], Mapping[str, object], Literal["request", "response"]]:
        plain_inputs: Final = _copy_plain_value(inputs, dump_models=True, pairs=pairs)
        return (
            cast(Mapping[str, object], plain_inputs) if type(plain_inputs) is dict else {},  # cast-ok: copy of a dict
            self._prepare_safe_request_data(request_data),
            input_type,
        )

    async def _run_compiled(
        self,
        compiled_function: Callable[..., object],
        inputs: Mapping[str, object],
        safe_request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
    ) -> object:
        """Run the user's function under the execution budget.

        A coroutine function is awaited on the event loop, so the budget bounds it at its
        await points and it is given up at the deadline even if it swallows cancellation. A
        plain function runs on a worker thread, which keeps a busy loop from stalling every
        other request and lets the runner interrupt it at the deadline.
        """
        label: Final = str(self.guardrail_name)
        if inspect.iscoroutinefunction(compiled_function):
            pending: Final = compiled_function(inputs, safe_request_data, input_type)
            return await await_with_timeout(pending, self.execution_timeout, label)
        call: Final = functools.partial(compiled_function, inputs, safe_request_data, input_type)
        deadline: Final = time.monotonic() + self.execution_timeout
        raw_result: Final = await call_off_loop_with_timeout(call, self.execution_timeout, label)
        if not asyncio.iscoroutine(raw_result):
            return raw_result
        return await await_with_timeout(raw_result, max(deadline - time.monotonic(), 0.0), label)

    def _prepare_safe_request_data(self, request_data: Mapping[str, object]) -> dict[str, object]:
        """
        Prepare a safe subset of request_data for code execution.

        This filters out sensitive information and provides only what's
        needed for guardrail logic.

        Args:
            request_data: The full request data

        Returns:
            Safe subset of request data
        """
        metadata: Final = {
            key: value
            for key, value in {
                **_metadata_bucket(request_data, "metadata"),
                **_metadata_bucket(request_data, "litellm_metadata"),
            }.items()
            if key != "user_api_key_auth"
        }
        if self.full_request_metadata:
            return {
                "model": request_data.get("model"),
                "user_id": metadata.get("user_api_key_user_id"),
                "team_id": metadata.get("user_api_key_team_id"),
                "end_user_id": metadata.get("user_api_key_end_user_id"),
                "metadata": metadata,
            }
        plain_metadata: Final = _copy_plain_fields(metadata)
        plain_model: Final = _plain_scalar(request_data.get("model"))
        return {
            "model": None if plain_model is _NON_PLAIN else plain_model,
            "user_id": plain_metadata.get("user_api_key_user_id"),
            "team_id": plain_metadata.get("user_api_key_team_id"),
            "end_user_id": plain_metadata.get("user_api_key_end_user_id"),
            "metadata": plain_metadata,
        }

    def _process_result(
        self,
        result: object,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        start_time: float,
    ) -> GenericGuardrailAPIInputs:
        """
        Process the result from the custom code function.

        Args:
            result: The return value from apply_guardrail
            inputs: The original inputs
            request_data: The request data
            input_type: "request" or "response"
            start_time: Unix timestamp of when the guardrail started running, used for the flagged log entry

        Returns:
            GenericGuardrailAPIInputs - possibly modified

        Raises:
            HTTPException: If action is "block"
        """
        if not isinstance(result, dict):
            verbose_proxy_logger.warning(
                "Custom code guardrail '%s': Expected dict result, got %s. Treating as allow.",
                self.guardrail_name,
                type(result).__name__,
            )
            return inputs

        action: Final = result.get("action", "allow")

        if action == "allow":
            verbose_proxy_logger.debug("Custom code guardrail '%s': Allowing %s", self.guardrail_name, input_type)
            return inputs

        elif action == "block":
            reason: Final = result.get("reason", "Blocked by custom code guardrail")
            detection_info: Final = result.get("detection_info", {})

            verbose_proxy_logger.info(
                "Custom code guardrail '%s': Blocking %s - %s", self.guardrail_name, input_type, reason
            )

            is_output: Final = input_type == "response"

            # For pre-call, raise passthrough exception to return synthetic response
            if not is_output:
                self.raise_passthrough_exception(
                    violation_message=reason,
                    request_data=request_data,
                    detection_info=detection_info,
                )

            # For post-call, raise HTTP exception
            raise HTTPException(
                status_code=400,
                detail={
                    "error": reason,
                    "guardrail": self.guardrail_name,
                    "detection_info": detection_info,
                },
            )

        elif action == "flag":
            flag_reason: Final = result.get("reason", "Flagged by custom code guardrail")
            verbose_proxy_logger.info(
                "Custom code guardrail '%s': Flagging %s - %s", self.guardrail_name, input_type, flag_reason
            )
            end_time: Final = time.time()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response={
                    "action": "flag",
                    "reason": flag_reason,
                    "input_type": input_type,
                    "metadata": result.get("metadata") or {},
                },
                request_data=request_data,
                guardrail_status="guardrail_flagged",
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
            )
            return inputs

        elif action == "modify":
            verbose_proxy_logger.debug("Custom code guardrail '%s': Modifying %s", self.guardrail_name, input_type)

            # Apply modifications
            modified_inputs: Final = dict(inputs)

            if "texts" in result and result["texts"] is not None:
                modified_inputs["texts"] = result["texts"]

            if "images" in result and result["images"] is not None:
                modified_inputs["images"] = result["images"]

            if "tool_calls" in result and result["tool_calls"] is not None:
                modified_inputs["tool_calls"] = result["tool_calls"]

            return cast(GenericGuardrailAPIInputs, modified_inputs)

        else:
            verbose_proxy_logger.warning(
                "Custom code guardrail '%s': Unknown action '%s'. Treating as allow.", self.guardrail_name, action
            )
            return inputs

    def update_custom_code(self, new_code: str) -> None:
        """
        Update the custom code and recompile.

        This method allows hot-reloading of guardrail logic without
        restarting the server.

        Args:
            new_code: The new source code

        Raises:
            CustomCodeCompilationError: If the new code fails to compile
        """
        with self._compile_lock:
            # Reset state
            old_function: Final = self._compiled_function
            old_code: Final = self.custom_code
            self._compiled_function = None
            self._compile_error = None

            try:
                self.custom_code = new_code
                self._do_compile()
                verbose_proxy_logger.info("Custom code guardrail '%s': Code updated successfully", self.guardrail_name)
            except SyntaxError as e:
                # Rollback on failure
                self.custom_code = old_code
                self._compiled_function = old_function
                self._compile_error = f"Syntax error in custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e
            except CustomCodeCompilationError:
                # Rollback on failure
                self.custom_code = old_code
                self._compiled_function = old_function
                raise
            except Exception as e:
                # Rollback on failure
                self.custom_code = old_code
                self._compiled_function = old_function
                self._compile_error = f"Failed to compile custom code: {e}"
                raise CustomCodeCompilationError(self._compile_error) from e

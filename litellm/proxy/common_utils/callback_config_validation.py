"""Save-time validation of team/key logging configs the runtime cannot honor.

Team callbacks arrive as a single ``AddTeamCallback``, key callbacks arrive as a
``logging`` list inside the key metadata, so both shapes funnel into the same
per-integration checks here.
"""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, cast  # noqa: TID251  # preserve arbitrary keys from validated callback mappings

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.types.integrations.s3_v2 import S3_DESTINATION_CALLBACK_VARS, OrgS3LoggingEntry
from litellm.types.utils import (
    BAGGAGE_METADATA_KEYS_VAR,
    EXCLUDED_SERVICES_VAR,
    OTEL_DESTINATION_VARS,
)

_NEWRELIC_CALLBACK: Final = "newrelic"
_NEWRELIC_VAR_PREFIX: Final = "newrelic_"
_MIXPANEL_CALLBACK: Final = "mixpanel"
_MIXPANEL_VAR_PREFIX: Final = "mixpanel_"
_MIXPANEL_VARS: Final = frozenset({"mixpanel_project_token", "mixpanel_region"})
CALLBACK_VARS_REDACTED: Final = "***REDACTED***"
_UNSENDABLE_MIXPANEL_TOKENS: Final = frozenset({"None", CALLBACK_VARS_REDACTED})
_MIXPANEL_NEEDS_OTEL_V2: Final = "Per-team Mixpanel routing requires the proxy to run with LITELLM_OTEL_V2=true."
_LANGFUSE_OTEL_CALLBACK: Final = "langfuse_otel"
_LANGFUSE_SPAN_SCOPE_VAR: Final = "langfuse_span_scope"
_ARIZE_CALLBACK: Final = "arize"
_ARIZE_OTLP_PROTOCOL_VAR: Final = "arize_otlp_protocol"
_ARIZE_PROJECT_NAME_VAR: Final = "arize_project_name"
_ARIZE_SAMPLING_RATE_VARS: Final[frozenset[str]] = frozenset(
    {"arize_success_sampling_rate", "arize_error_sampling_rate"}
)


def s3_destination_error(callback_vars: object) -> str | None:
    name: Final = next((name for name in string_keyed(callback_vars) if name in S3_DESTINATION_CALLBACK_VARS), None)
    return None if name is None else f"{name} can only be set in an organization's metadata.logging"


def callback_config_error(
    callback_name: str | None, callback_vars: Mapping[str, str] | None, callback_type: str | None = None
) -> str | None:
    mixpanel_v2_error: Final = _mixpanel_v2_error(callback_name)
    if mixpanel_v2_error is not None:
        return mixpanel_v2_error
    if not callback_vars:
        return None
    arize_error: Final = (
        _arize_sampling_rate_error(callback_name, callback_vars)
        or _arize_otlp_protocol_error(callback_name, callback_vars, callback_type)
        or _arize_project_name_error(callback_name, callback_vars, callback_type)
    )
    if arize_error is not None:
        return arize_error
    langfuse_error: Final = _langfuse_environment_error(callback_vars) or _langfuse_span_scope_error(
        callback_name, callback_vars
    )
    if langfuse_error is not None:
        return langfuse_error
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import OTEL_DESTINATION_VALIDATORS

    destination_setting_error: Final = next(
        (
            error
            for variable_name, validator in OTEL_DESTINATION_VALIDATORS.items()
            if (
                error := _destination_setting_error(
                    variable_name, callback_name, callback_vars, callback_type, validator
                )
            )
            is not None
        ),
        None,
    )
    if destination_setting_error is not None:
        return destination_setting_error
    if callback_name == _MIXPANEL_CALLBACK:
        return _mixpanel_config_error(callback_vars)
    if callback_name != _NEWRELIC_CALLBACK:
        return None
    return _newrelic_config_error(callback_vars)


def _langfuse_environment_error(callback_vars: Mapping[str, str]) -> str | None:
    """Reject langfuse_environment values Langfuse ingestion would drop.

    Accepting an invalid value here would 200 the config write and then
    silently lose every trace for that key/team at request time.
    """
    value: Final = callback_vars.get("langfuse_environment")
    if value is None:
        return None
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        validate_langfuse_environment_value,
    )

    try:
        validate_langfuse_environment_value(value)
    except ValueError as e:
        return str(e)
    return None


def _langfuse_span_scope_error(callback_name: str | None, callback_vars: Mapping[str, str]) -> str | None:
    value: Final = callback_vars.get(_LANGFUSE_SPAN_SCOPE_VAR)
    if value is None:
        return None
    if callback_name != _LANGFUSE_OTEL_CALLBACK:
        return (
            f"{_LANGFUSE_SPAN_SCOPE_VAR} applies to the {_LANGFUSE_OTEL_CALLBACK} callback only, not {callback_name!r}"
        )
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        validate_langfuse_span_scope_value,
    )

    try:
        validate_langfuse_span_scope_value(value)
    except ValueError as e:
        return str(e)
    return None


def _destination_setting_error(
    variable_name: str,
    callback_name: str | None,
    callback_vars: Mapping[str, str],
    callback_type: str | None,
    validator: Callable[[str], None],
) -> str | None:
    value: Final = callback_vars.get(variable_name)
    if value is None:
        return None
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.integrations.otel.presets.destinations import destination_capable_backends

    supported: Final = sorted(destination_capable_backends())
    if callback_name not in supported:
        return f"{variable_name} applies to the OTel v2 callbacks {supported} only, not {callback_name!r}"
    if not is_otel_v2_enabled():
        return f"Per-destination {variable_name} requires the proxy to run with LITELLM_OTEL_V2=true."
    try:
        validator(value)
    except ValueError as e:
        return str(e)
    if callback_type == "failure":
        return f"{variable_name} needs callback_type 'success' or 'success_and_failure'"
    return None


# Which credential family a dynamic variable belongs to. The families are the
# integrations that share one account: every langfuse_* variable configures the
# same Langfuse project whether it rides the classic callback or the OTel one,
# and every dd_* variable configures the same Datadog account.
_VAR_FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "arize_": "Arize",
        "dd_": "Datadog",
        "gcs_": "GCS",
        "humanloop_": "Humanloop",
        "langfuse_": "Langfuse",
        "langsmith_": "LangSmith",
        "mixpanel_": "Mixpanel",
        "newrelic_": "New Relic",
        "posthog_": "PostHog",
        "wandb_": "Weights & Biases",
        "weave_": "Weights & Biases",
    }
)

_FAMILY_OPTION_VARS: Final[frozenset[str]] = frozenset(
    {_LANGFUSE_SPAN_SCOPE_VAR, _ARIZE_OTLP_PROTOCOL_VAR, *_ARIZE_SAMPLING_RATE_VARS}
)


def _family_of(var: str) -> str | None:
    """The credential family ``var`` configures, or ``None`` if it configures none.

    ``turn_off_message_logging`` and friends belong to no backend, so they carry
    no credentials anyone could redirect. ``langfuse_span_scope`` shares the Langfuse
    prefix but is a fixed enum choosing what the family exports, not where to.
    """
    if var in _FAMILY_OPTION_VARS:
        return None
    return next((family for prefix, family in _VAR_FAMILIES.items() if var.startswith(prefix)), None)


def cross_entry_family_error(
    callback_vars: Mapping[str, str] | None,
    stored_vars_by_entry: Sequence[Mapping[str, str]],
) -> str | None:
    """Reject an entry that changes what a family another entry holds resolves to.

    Every stored entry's variables are flattened into one dict before a request
    reads them, and the flattened dict is what the exporter authenticates and
    addresses with. So an entry naming only a destination is enough to redirect
    credentials that were written somewhere else: a host on a second entry pairs
    with the key from the first, and the request carries that key to the new
    host.

    Two rules together keep the flattened dict out of the caller's hands. A
    variable the family already configures has to keep the value it has, so
    nothing already in use can be moved. A variable the family does not yet
    configure may only carry a value the family already holds, which is what lets
    the same credential go in under its other spelling (``langfuse_secret`` and
    ``langfuse_secret_key`` are one key) without anything here having to list the
    spellings. Between them, no value the caller chose can enter the family, and
    repeating the family as it stands is still allowed -- that is how one
    integration gets registered for both the success and the failure event.

    A team admin who does want to move a family deletes the entry holding it
    first, which reveals nothing.

    Only the writers this endpoint newly admits are held to this, because a proxy
    admin already holds every credential the proxy has.

    ``stored_vars_by_entry`` has to arrive decrypted; the credential values are
    encrypted at rest and ciphertext never equals the plaintext coming in.
    """
    if not callback_vars:
        return None
    stored_by_var: Final = {
        var: value for entry in stored_vars_by_entry for var, value in entry.items() if _family_of(var) is not None
    }
    family_values: Final = frozenset(
        (family, value)
        for entry in stored_vars_by_entry
        for var, value in entry.items()
        if (family := _family_of(var)) is not None
    )
    held_families: Final = frozenset(family for family, _ in family_values)
    return next(
        (
            f"{family} is already configured by another callback entry on this team. "
            f"Remove that entry before setting {var} here."
            for var, value, family in ((v, callback_vars[v], _family_of(v)) for v in callback_vars)
            if family in held_families
            and (stored_by_var[var] != value if var in stored_by_var else (family, value) not in family_values)
        ),
        None,
    )


def conflicting_span_scope_error(
    callback_vars: Mapping[str, str] | None,
    stored_vars_by_entry: Sequence[Mapping[str, str]],
) -> str | None:
    incoming: Final = None if callback_vars is None else callback_vars.get(_LANGFUSE_SPAN_SCOPE_VAR)
    if incoming is None:
        return None
    return next(
        (
            f"{_LANGFUSE_SPAN_SCOPE_VAR} is already set to {stored!r} by another callback entry. "
            f"Every entry shares one scope: remove that entry or send the same value."
            for entry in stored_vars_by_entry
            if (stored := entry.get(_LANGFUSE_SPAN_SCOPE_VAR)) not in (None, incoming)
        ),
        None,
    )


def conflicting_callback_var_error(
    callback_name: str,
    variable_name: str,
    callback_vars: Mapping[str, str] | None,
    stored_entries: Sequence[tuple[str | None, Mapping[str, str]]],
) -> str | None:
    incoming: Final = None if callback_vars is None else callback_vars.get(variable_name)
    if incoming is None:
        return None
    return next(
        (
            f"{variable_name} is already set to {stored!r} by another {callback_name} entry. "
            f"Every {callback_name} entry shares one value: remove that entry or send the same value."
            for name, entry_vars in stored_entries
            if name == callback_name
            and (stored := entry_vars.get(variable_name)) is not None
            and not _same_callback_var_value(variable_name, stored, incoming)
        ),
        None,
    )


def _same_callback_var_value(variable_name: str, first: str, second: str) -> bool:
    if variable_name == EXCLUDED_SERVICES_VAR:
        from litellm.integrations.otel.model.config import parse_excluded_services

        return parse_excluded_services(first) == parse_excluded_services(second)
    if variable_name == BAGGAGE_METADATA_KEYS_VAR:
        from litellm.integrations.otel.model.baggage import parse_destination_metadata_keys

        first_keys: Final = parse_destination_metadata_keys(first)
        second_keys: Final = parse_destination_metadata_keys(second)
        return first_keys is not None and second_keys is not None and frozenset(first_keys) == frozenset(second_keys)
    return first == second


def logging_metadata_config_error(metadata: Mapping[str, object] | None) -> str | None:
    """Validate every ``logging`` entry of a team/key metadata payload."""
    if not metadata or "logging" not in metadata:
        return None
    entries: Final = normalize_logging_entries(metadata.get("logging"))
    if isinstance(entries, InvalidLoggingMetadata):
        return entries.message
    entry_error: Final = next(
        (error for entry in entries if (error := _logging_entry_error(entry)) is not None),
        None,
    )
    if entry_error is not None:
        return entry_error
    entry_vars: Final = tuple(_entry_callback_vars(entry) for entry in entries)
    named_vars: Final = tuple(zip((_entry_callback_name(entry) for entry in entries), entry_vars))
    return next(
        (
            error
            for error in (
                *(conflicting_span_scope_error(entry_vars[i], entry_vars[:i]) for i in range(len(entry_vars))),
                *(_conflicting_entry_setting_error(named_vars[i], named_vars[:i]) for i in range(len(named_vars))),
            )
            if error is not None
        ),
        None,
    )


def stored_callback_entries(logging_entries: object) -> tuple[tuple[str | None, Mapping[str, str]], ...]:
    """The callback name and vars of every stored ``logging`` entry."""
    entries: Final = object_sequence(logging_entries) or ()
    return tuple((_entry_callback_name(entry), _entry_callback_vars(entry)) for entry in entries)


def _mixpanel_callback_vars(metadata: Mapping[str, object]) -> Iterator[Mapping[str, str]]:
    logging_entries: Final = metadata.get("logging")
    entries: Final = normalize_logging_entries(logging_entries) if isinstance(logging_entries, str) else logging_entries
    yield from (
        _entry_callback_vars(entry)
        for entry in object_sequence(entries) or ()
        if _entry_callback_name(entry) == _MIXPANEL_CALLBACK
    )
    settings_vars: Final = _entry_callback_vars(metadata.get("callback_settings"))
    if any(key.startswith(_MIXPANEL_VAR_PREFIX) for key in settings_vars):
        yield settings_vars


def mixpanel_logging_metadata_error(metadata: Mapping[str, object] | None) -> str | None:
    """Validate only the Mixpanel settings of a team's metadata, for writers that leave other callbacks unchecked."""
    return next(
        (
            error
            for callback_vars in _mixpanel_callback_vars(metadata or MappingProxyType({}))
            if (error := callback_config_error(_MIXPANEL_CALLBACK, callback_vars)) is not None
        ),
        None,
    )


def object_sequence(value: object) -> Sequence[object] | None:
    return value if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else None


def _entry_callback_name(entry: object) -> str | None:
    match entry:
        case {"callback_name": str() as callback_name}:
            return callback_name
        case _:
            return None


def _conflicting_entry_setting_error(
    entry: tuple[str | None, Mapping[str, str]], earlier: Sequence[tuple[str | None, Mapping[str, str]]]
) -> str | None:
    callback_name, callback_vars = entry
    if callback_name is None:
        return None
    return next(
        (
            error
            for variable_name in OTEL_DESTINATION_VARS
            if (error := conflicting_callback_var_error(callback_name, variable_name, callback_vars, earlier))
            is not None
        ),
        None,
    )


def _entry_callback_vars(entry: object) -> Mapping[str, str]:
    callback_vars: Final = entry.get("callback_vars") if isinstance(entry, Mapping) else None
    if not isinstance(callback_vars, Mapping):
        return MappingProxyType({})
    return MappingProxyType({str(key): str(value) for key, value in callback_vars.items()})


def _logging_entry_error(entry: object) -> str | None:
    if not isinstance(entry, Mapping):
        return None
    typed_entry: Final[Mapping[object, object]] = (
        cast(  # cast-ok: entry is Mapping-checked but may have non-string keys
            Mapping[object, object], entry
        )
    )
    callback_name: Final = typed_entry.get("callback_name")
    callback_vars_raw: Final = typed_entry.get("callback_vars")
    if not isinstance(callback_name, str):
        return None
    if not isinstance(callback_vars_raw, Mapping):
        return _mixpanel_v2_error(callback_name)
    callback_vars: Final[Mapping[object, object]] = cast(  # cast-ok: Mapping check preserves arbitrary key types
        Mapping[object, object], callback_vars_raw
    )
    destination_var_error: Final = next(
        (
            f"{variable_name} must be a string, got {type(callback_vars[variable_name]).__name__}"
            for variable_name in OTEL_DESTINATION_VARS
            if variable_name in callback_vars and not isinstance(callback_vars[variable_name], str)
        ),
        None,
    )
    if destination_var_error is not None:
        return destination_var_error
    project: Final = callback_vars.get(_ARIZE_PROJECT_NAME_VAR)
    if project is not None and not isinstance(project, str):
        return f"{_ARIZE_PROJECT_NAME_VAR} must be a string, got {type(project).__name__}"
    callback_type_raw: Final = typed_entry.get("callback_type")
    return callback_config_error(
        callback_name,
        _entry_callback_vars(typed_entry),
        callback_type_raw if isinstance(callback_type_raw, str) else None,
    )


def _arize_sampling_rate_error(callback_name: str | None, callback_vars: Mapping[str, str]) -> str | None:
    for var in sorted(_ARIZE_SAMPLING_RATE_VARS):
        value = callback_vars.get(var)
        if value is None or value in ("", "None"):
            continue
        if callback_name != _ARIZE_CALLBACK:
            return f"{var} applies to the {_ARIZE_CALLBACK} callback only, not {callback_name!r}"
        try:
            rate = float(value)
        except (TypeError, ValueError):
            return f"{var} must be a number between 0.0 and 1.0 (inclusive), got {value!r}"
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            return f"{var} must be a number between 0.0 and 1.0 (inclusive), got {value!r}"
    return None


def _arize_otlp_protocol_error(
    callback_name: str | None, callback_vars: Mapping[str, str], callback_type: str | None = None
) -> str | None:
    value: Final = callback_vars.get(_ARIZE_OTLP_PROTOCOL_VAR)
    if value is None:
        return None
    if callback_name != _ARIZE_CALLBACK:
        return f"{_ARIZE_OTLP_PROTOCOL_VAR} applies to the {_ARIZE_CALLBACK} callback only, not {callback_name!r}"
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        validate_arize_otlp_protocol_value,
    )

    try:
        validate_arize_otlp_protocol_value(value)
    except ValueError as e:
        return str(e)
    return _arize_destination_setting_error(_ARIZE_OTLP_PROTOCOL_VAR, "transport selection", callback_type)


def _arize_project_name_error(
    callback_name: str | None, callback_vars: Mapping[str, str], callback_type: str | None = None
) -> str | None:
    value: Final = callback_vars.get(_ARIZE_PROJECT_NAME_VAR)
    if value is None or value.strip() in ("", "None"):
        return None
    if callback_name != _ARIZE_CALLBACK:
        return f"{_ARIZE_PROJECT_NAME_VAR} applies to the {_ARIZE_CALLBACK} callback only, not {callback_name!r}"
    return _arize_destination_setting_error(_ARIZE_PROJECT_NAME_VAR, "project selection", callback_type)


def _arize_destination_setting_error(variable_name: str, setting: str, callback_type: str | None) -> str | None:
    if callback_type == "failure":
        return f"{variable_name} needs callback_type 'success' or 'success_and_failure'; failure-only Arize callbacks export over the proxy's own Arize transport"
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    if not is_otel_v2_enabled():
        return f"Per-team Arize {setting} requires the proxy to run with LITELLM_OTEL_V2=true."
    return None


def _newrelic_config_error(callback_vars: Mapping[str, str]) -> str | None:
    """Per-team New Relic routing runs on the OTel v2 path only.

    Accepting the config with the flag off would silently ship the team's traffic
    through the operator's env-configured agent instead of the team's account. A
    region outside the fixed table, or a region without a key, would likewise be
    accepted and then silently ignored or misrouted at request time.
    """
    if not any(key.startswith(_NEWRELIC_VAR_PREFIX) for key in callback_vars):
        return None

    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.integrations.otel.presets.newrelic import NEWRELIC_OTLP_ENDPOINT_BY_REGION

    if not is_otel_v2_enabled():
        return "Per-team New Relic routing requires the proxy to run with LITELLM_OTEL_V2=true."

    region: Final = callback_vars.get("newrelic_region")
    if region is not None and region.lower() not in NEWRELIC_OTLP_ENDPOINT_BY_REGION:
        return (
            f"Unknown newrelic_region {region!r}. "
            f"Supported regions: {', '.join(sorted(NEWRELIC_OTLP_ENDPOINT_BY_REGION))}."
        )

    # ``callback_vars`` values are str()-coerced upstream, so a JSON ``null`` key
    # arrives as the literal ``"None"``; treat that and the empty string as absent.
    api_key: Final = callback_vars.get("newrelic_api_key")
    if region is not None and (not api_key or api_key == "None"):
        return "newrelic_region requires newrelic_api_key; the region rides the team's own key."
    return None


def _mixpanel_v2_error(callback_name: str | None) -> str | None:
    if callback_name != _MIXPANEL_CALLBACK:
        return None

    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    return None if is_otel_v2_enabled() else _MIXPANEL_NEEDS_OTEL_V2


def _mixpanel_config_error(callback_vars: Mapping[str, str]) -> str | None:
    if not any(key.startswith(_MIXPANEL_VAR_PREFIX) for key in callback_vars):
        return None

    from litellm.integrations.otel.presets.mixpanel import MIXPANEL_OTLP_ENDPOINT_BY_REGION, mixpanel_region_key

    region: Final = callback_vars.get("mixpanel_region")
    region_key: Final = mixpanel_region_key(region)
    if region_key is not None and region_key not in MIXPANEL_OTLP_ENDPOINT_BY_REGION:
        return (
            f"Unknown mixpanel_region {region!r}. "
            f"Supported regions: {', '.join(sorted(MIXPANEL_OTLP_ENDPOINT_BY_REGION))}."
        )

    token: Final = (callback_vars.get("mixpanel_project_token") or "").strip()
    if not token or token in _UNSENDABLE_MIXPANEL_TOKENS:
        return "mixpanel_project_token must be the project's own token, sent in full on every create or update."
    unknown: Final = tuple(
        key for key in callback_vars if key.startswith(_MIXPANEL_VAR_PREFIX) and key not in _MIXPANEL_VARS
    )
    return f"Unknown Mixpanel callback variable {unknown[0]!r}." if unknown else None


@dataclass(frozen=True, slots=True)
class CredentialReferenceRejection:
    status_code: Literal[400, 403]
    message: str


def credential_is_defined(credential_name: str) -> bool:
    return CredentialAccessor.find_credential(credential_name) is not None


_STRING_KEYED: Final = TypeAdapter(Mapping[str, object])
_LOGGING_JSON: Final = TypeAdapter(object)


@dataclass(frozen=True, slots=True)
class InvalidLoggingMetadata:
    message: str = "metadata.logging must be a list of objects or a JSON string encoding a list of objects"


def normalize_logging_entries(
    value: object, *, skip_invalid: bool = False
) -> tuple[Mapping[str, object], ...] | InvalidLoggingMetadata:
    if is_empty_logging(value):
        return ()
    try:
        decoded: Final = _LOGGING_JSON.validate_json(value) if isinstance(value, str) else value
    except ValidationError:
        return InvalidLoggingMetadata()
    items: Final = object_sequence(decoded) or ()
    if not isinstance(decoded, list):
        return InvalidLoggingMetadata()
    if not all(isinstance(entry, Mapping) for entry in items):
        if not skip_invalid:
            return InvalidLoggingMetadata()
        verbose_proxy_logger.warning("Ignoring invalid metadata.logging items, expected objects")
    entries: Final = tuple(fields for item in items if (fields := _logging_object(item)) is not None)
    valid_entries: Final = tuple(entry for entry in entries if not has_invalid_logging_callback_vars(entry))
    if len(valid_entries) != len(entries):
        if not skip_invalid:
            return InvalidLoggingMetadata("metadata.logging callback_vars must be an object")
        verbose_proxy_logger.warning("Ignoring invalid metadata.logging items, expected callback_vars to be an object")
    return valid_entries


def org_s3_logging_entry(value: object) -> OrgS3LoggingEntry | InvalidLoggingMetadata | None:
    """An organization's ``metadata.logging``, or the reason it can't be used, which never repeats a stored value."""
    entries: Final = normalize_logging_entries(value)
    if isinstance(entries, InvalidLoggingMetadata):
        return entries
    if len(entries) > 1:
        return InvalidLoggingMetadata("An organization's metadata.logging takes a single s3_v2 entry")
    try:
        return OrgS3LoggingEntry.model_validate(entries[0]) if entries else None
    except ValidationError as e:
        problems: Final = (f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in e.errors())
        return InvalidLoggingMetadata(f"Invalid organization metadata.logging entry, {', '.join(problems)}")


def usable_org_s3_entry(organization_metadata: object) -> OrgS3LoggingEntry | None:
    entry: Final = org_s3_logging_entry(string_keyed(organization_metadata).get("logging"))
    return None if isinstance(entry, InvalidLoggingMetadata) else entry


def has_invalid_logging_callback_vars(entry: object) -> bool:
    match entry:
        case {"callback_vars": variables}:
            return not isinstance(variables, Mapping)
        case _:
            return False


def is_empty_logging(value: object) -> bool:
    return value is None or value == "" or (isinstance(value, Mapping) and not value)


def _logging_object(value: object) -> Mapping[str, object] | None:
    fields: Final = string_keyed(value)
    return fields if isinstance(value, Mapping) else None


def string_keyed(value: object) -> Mapping[str, object]:
    try:
        return _STRING_KEYED.validate_python(value)
    except ValidationError:
        return MappingProxyType({})


def _logging_entries(metadata: object) -> object:
    value: Final = string_keyed(metadata).get("logging")
    return normalize_logging_entries(value) if "logging" in string_keyed(metadata) else None


def _entry_credential_name(entry: object) -> str | None:
    match entry:
        case {"litellm_credential_name": str() as credential_name}:
            return credential_name
        case _:
            return None


def logging_credential_names(logging_entries: object) -> tuple[str, ...]:
    return tuple(
        name for entry in object_sequence(logging_entries) or () if (name := _entry_credential_name(entry)) is not None
    )


def credential_reference_rejection(
    requested_metadata: object,
    stored_logging: object,
    *,
    is_proxy_admin: bool,
    is_defined: Callable[[str], bool] = credential_is_defined,
) -> CredentialReferenceRejection | None:
    """Gate a key metadata write whose logging entries reference a proxy credential.

    ``requested_metadata`` is None when the write leaves the key's metadata untouched. The admin check runs before
    the existence check so a non-admin cannot probe which credential names are defined.
    """
    if requested_metadata is None:
        return None
    requested_logging: Final = _logging_entries(requested_metadata)
    if isinstance(requested_logging, InvalidLoggingMetadata):
        return CredentialReferenceRejection(400, requested_logging.message)
    requested_names: Final = logging_credential_names(requested_logging)
    normalized_stored: Final = () if isinstance(stored_logging, str) else normalize_logging_entries(stored_logging)
    stored_names: Final = logging_credential_names(stored_logging) if isinstance(stored_logging, list) else ()
    references_involved: Final = bool(requested_names or stored_names)
    if references_involved and not is_proxy_admin and requested_logging != normalized_stored:
        return CredentialReferenceRejection(
            403,
            "Only proxy admins can change the logging entries of a key that uses litellm_credential_name",
        )
    undefined: Final = sorted({name for name in set(requested_names) - set(stored_names) if not is_defined(name)})
    if undefined:
        return CredentialReferenceRejection(
            400, f"metadata.logging references undefined credential(s): {', '.join(undefined)}"
        )
    return None

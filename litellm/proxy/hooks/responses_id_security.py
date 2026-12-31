"""
Security hook to prevent user B from seeing response from user A.

This hook uses the DBSpendUpdateWriter to batch-write response IDs to the database
instead of writing immediately on each request.
"""

import base64
import hmac
import json
import re
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    loads_json_object,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.managed_resources.isolation import resolve_resource_owner_id
from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    BaseLiteLLMOpenAIResponseObject,
    ResponsesAPIResponse,
)
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.utils import (
    ADDRESSED_COMPARISON_RESPONSE_ID_FIELD,
    ADDRESSED_RESPONSE_ID_FIELD,
    CallTypesLiteral,
    LLMResponseTypes,
    SpecialEnums,
)

if TYPE_CHECKING:
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth


_RESPONSES_API_PROVIDER_PREFIX: Final = "/openai"
_RESPONSES_API_ROUTES: Final = frozenset({"/v1/responses", "/responses"})
_ADDRESSED_RESPONSE_ID_FIELD_BY_CALL_TYPE: Final[Mapping[str, str]] = MappingProxyType(
    {
        "aresponses": "previous_response_id",
        "acompact_responses": "previous_response_id",
        "aget_responses": "response_id",
        "adelete_responses": "response_id",
        "acancel_responses": "response_id",
        "alist_input_items": "response_id",
    }
)

_UNMANAGED_RESPONSE_ID_DETAIL: Final = (
    "Forbidden. This response id was not issued by this proxy, so the proxy cannot tell who owns it. "
    "To let keys address responses this proxy did not issue, set "
    "general_settings::allow_unmanaged_response_ids to True in the config.yaml file."
)
_UNMANAGED_ITEM_ID_DETAIL: Final = (
    "Forbidden. This input references an item id this proxy did not issue, so the proxy cannot tell who owns it. "
    "To let keys reference items this proxy did not issue, set "
    "general_settings::allow_unmanaged_response_ids to True in the config.yaml file."
)
_FOREIGN_ITEM_ID_DETAIL: Final = (
    "Forbidden. This item id was issued to a different user or team than the one this key belongs to."
)
_PROXY_ADMIN_ROLES: Final = frozenset({LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN.value})
_ITEM_ID_TAG_SEPARATOR: Final = "."
_ITEM_ID_TAG_KEY_SALT: Final = b"litellm_proxy:responses_api:item_id_tag:v1"
_ITEM_ID_TAG_BYTES: Final = 16
_ITEM_ID_TAG_PATTERN: Final = re.compile(r"[A-Za-z0-9_-]{22}")
_BINDING_FLAGS: Final[Mapping[tuple[bool, bool], str]] = MappingProxyType(
    {(True, False): "1", (False, True): "2", (True, True): "3"}
)
_ITEM_ID_BINDINGS: Final[Mapping[str, tuple[bool, bool]]] = MappingProxyType(
    {flag: binding for binding, flag in _BINDING_FLAGS.items()}
)
_ITEM_ID_FIELDS: Final = ("id",)
_APPROVAL_LINKED_ID_FIELDS: Final = ("id", "approval_request_id")
_APPROVAL_LINKED_ITEM_TYPES: Final = frozenset({"mcp_approval_response", "mcp_call"})
_APPROVAL_REFERENCE_ITEM_TYPE: Final = "mcp_approval_response"
_APPROVAL_REQUEST_ID_FIELD: Final = "approval_request_id"
_REFERENCE_ONLY_ITEM_KEYS: Final = frozenset({"id", "type"})
_INPUT_ITEMS_ROUTE_SUFFIX: Final = "/input_items"
_NATIVE_RESPONSES_ROUTES: Final = frozenset({*_RESPONSES_API_ROUTES, _RESPONSES_API_PROVIDER_PREFIX + "/v1/responses"})
_INPUT_ITEMS_REQUEST_CURSORS: Final = ("after", "before")
_INPUT_ITEMS_PAGE_CURSORS: Final = ("first_id", "last_id")


def _response_owner_id(user_api_key_dict: "UserAPIKeyAuth") -> str | None:
    if user_api_key_dict.user_id == "":
        return resolve_resource_owner_id(user_api_key_dict.model_copy(update={"user_id": None}))
    return resolve_resource_owner_id(user_api_key_dict)


def _proxy_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return general_settings


def _proxy_signing_key() -> str | None:
    import os

    from litellm.proxy.proxy_server import master_key

    salt_key: Final = os.getenv("LITELLM_SALT_KEY", None)
    return master_key if salt_key is None else salt_key


_RESPONSE_PAYLOAD_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_REQUEST_DATA_ADAPTER: Final = TypeAdapter(dict[str, object])
_ResponseObjectT = TypeVar("_ResponseObjectT", bound=BaseLiteLLMOpenAIResponseObject)
_AddressedResultT = TypeVar("_AddressedResultT", bound=ResponsesAPIResponse | DeleteResponseResult)


def _response_payload(response_obj: object) -> Mapping[str, object] | None:
    try:
        return _RESPONSE_PAYLOAD_ADAPTER.validate_python(response_obj)
    except ValidationError:
        return None


def _rewrite_advertised_id(
    event: _ResponseObjectT,
    rewrite: Callable[[str], str],
) -> _ResponseObjectT:
    event_id: Final = getattr(event, "id", None)
    if isinstance(event_id, str) and event_id.startswith("resp_"):
        setattr(event, "id", rewrite(event_id))
        return event

    nested: Final = getattr(event, "response", None)
    if isinstance(nested, ResponsesAPIResponse):
        setattr(nested, "id", rewrite(nested.id))
        setattr(event, "response", nested)
        return event

    payload: Final = _response_payload(nested)
    if payload is None:
        return event

    payload_id: Final = payload.get("id")
    if not isinstance(payload_id, str):
        return event

    rewritten: Final = {**payload, "id": rewrite(payload_id)}
    setattr(event, "response", rewritten)
    return event


def _streams_response_ids(request_route: str | None) -> bool:
    if request_route is None:
        return False
    canonical: Final = (
        request_route[len(_RESPONSES_API_PROVIDER_PREFIX) :]
        if request_route.startswith(_RESPONSES_API_PROVIDER_PREFIX + "/")
        else request_route
    )
    parent, _, response_id = canonical.rpartition("/")
    return canonical in _RESPONSES_API_ROUTES or (parent in _RESPONSES_API_ROUTES and response_id != "")


_NO_HELD_IDS: Final[Mapping[str, str]] = MappingProxyType({})


def _lists_input_items(request_route: str | None) -> bool:
    if not isinstance(request_route, str) or not request_route.endswith(_INPUT_ITEMS_ROUTE_SUFFIX):
        return False
    parent, _, response_id = request_route.removesuffix(_INPUT_ITEMS_ROUTE_SUFFIX).rpartition("/")
    return parent in _NATIVE_RESPONSES_ROUTES and response_id != ""


@dataclass(frozen=True, slots=True)
class _ItemOwner:
    owner_id: str | None
    team_id: str | None


@dataclass(frozen=True, slots=True)
class _TaggedItemId:
    raw_id: str
    binds_owner: bool
    binds_team: bool
    tag: str


def _item_owner(user_api_key_dict: "UserAPIKeyAuth") -> _ItemOwner:
    return _ItemOwner(
        owner_id=_response_owner_id(user_api_key_dict) or None,
        team_id=user_api_key_dict.team_id or None,
    )


@cache
def _item_id_tag_key(signing_key: str) -> bytes:
    return hmac.digest(_ITEM_ID_TAG_KEY_SALT, signing_key.encode(), "sha256")


def _item_id_tag(signing_key: str, raw_id: str, owner: _ItemOwner) -> str:
    message: Final = json.dumps([raw_id, owner.owner_id, owner.team_id], separators=(",", ":")).encode()
    digest: Final = hmac.digest(_item_id_tag_key(signing_key), message, "sha256")[:_ITEM_ID_TAG_BYTES]
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def _tagged_item_id(item_id: str) -> _TaggedItemId | None:
    raw_id, _, suffix = item_id.rpartition(_ITEM_ID_TAG_SEPARATOR)
    binding: Final = _ITEM_ID_BINDINGS.get(suffix[:1])
    tag: Final = suffix[1:]
    if not raw_id or binding is None or _ITEM_ID_TAG_PATTERN.fullmatch(tag) is None:
        return None
    binds_owner, binds_team = binding
    return _TaggedItemId(raw_id=raw_id, binds_owner=binds_owner, binds_team=binds_team, tag=tag)


def _item_id_fields(item_type: object) -> tuple[str, ...]:
    return _APPROVAL_LINKED_ID_FIELDS if item_type in _APPROVAL_LINKED_ITEM_TYPES else _ITEM_ID_FIELDS


def _references_stored_item(fields: Mapping[str, object], id_field: str) -> bool:
    if id_field == _APPROVAL_REQUEST_ID_FIELD:
        return fields.get("type") == _APPROVAL_REFERENCE_ITEM_TYPE
    return fields.get("type") == "item_reference" or fields.keys() <= _REFERENCE_ONLY_ITEM_KEYS


_ItemIdAuthorizer: TypeAlias = Callable[[str, bool], str | None]


def _input_item_with(item: object, authorize: _ItemIdAuthorizer) -> object:
    fields: Final = as_str_mapping(item)
    if fields is None:
        return item
    authorized: Final = {
        name: authorize(item_id, _references_stored_item(fields, name))
        for name in _item_id_fields(fields.get("type"))
        if isinstance(item_id := fields.get(name), str) and item_id
    }
    unchanged: Final = all(fields.get(name) == authorized_id for name, authorized_id in authorized.items())
    if unchanged:
        return item
    dropped: Final = frozenset(name for name, authorized_id in authorized.items() if authorized_id is None)
    return {name: authorized.get(name, value) for name, value in fields.items() if name not in dropped}


def _input_with(request_input: object, authorize: _ItemIdAuthorizer) -> Sequence[object] | None:
    items: Final = as_object_list(request_input)
    if items is None:
        return None
    return [_input_item_with(item, authorize) for item in items]


def _input_fields_with(data: Mapping[str, object], authorize: _ItemIdAuthorizer) -> Mapping[str, object]:
    authorized_input: Final = _input_with(data.get("input"), authorize)
    extra_body: Final = as_str_mapping(data.get("extra_body"))
    authorized_extra_input: Final = None if extra_body is None else _input_with(extra_body.get("input"), authorize)
    return {
        **({} if authorized_input is None else {"input": authorized_input}),
        **(
            {}
            if extra_body is None or authorized_extra_input is None
            else {"extra_body": {**extra_body, "input": authorized_extra_input}}
        ),
    }


def _managed_id_fields(read: Callable[[str], object], manage: Callable[[str], str]) -> Mapping[str, str]:
    return {
        name: manage(item_id)
        for name in _item_id_fields(read("type"))
        if isinstance(item_id := read(name), str) and item_id
    }


def _with_managed_item_id(item: object, manage: Callable[[str], str]) -> object:
    if isinstance(item, BaseModel):
        model_updates: Final = _managed_id_fields(lambda name: attribute_or_none(item, name), manage)
        return item.model_copy(update=model_updates) if model_updates else item
    fields: Final = as_str_mapping(item)
    if fields is None:
        return item
    updates: Final = _managed_id_fields(fields.get, manage)
    return {**fields, **updates} if updates else item


def _with_managed_item_ids(items: Sequence[object], manage: Callable[[str], str]) -> Sequence[object]:
    return [_with_managed_item_id(item, manage) for item in items]


def _with_managed_output(container: object, manage: Callable[[str], str]) -> object:
    if isinstance(container, BaseModel):
        model_output: Final = as_object_list(attribute_or_none(container, "output"))
        if not model_output:
            return container
        return container.model_copy(update={"output": _with_managed_item_ids(model_output, manage)})
    fields: Final = as_str_mapping(container)
    output: Final = None if fields is None else as_object_list(fields.get("output"))
    if fields is None or not output:
        return container
    return {**fields, "output": _with_managed_item_ids(output, manage)}


def _managed_stream_event_fields(read: Callable[[str], object], manage: Callable[[str], str]) -> Mapping[str, object]:
    item_id: Final = read("item_id")
    item: Final = read("item")
    nested: Final = read("response")
    output: Final = as_object_list(read("output"))
    managed_item: Final = None if item is None else _with_managed_item_id(item, manage)
    managed_nested: Final = None if nested is None else _with_managed_output(nested, manage)
    return {
        **({"item_id": manage(item_id)} if isinstance(item_id, str) and item_id else {}),
        **({} if managed_item is item else {"item": managed_item}),
        **({} if managed_nested is nested else {"response": managed_nested}),
        **({"output": _with_managed_item_ids(output, manage)} if output else {}),
    }


def _with_managed_stream_item_ids(event: _ResponseObjectT, manage: Callable[[str], str]) -> _ResponseObjectT:
    updates: Final = _managed_stream_event_fields(lambda name: attribute_or_none(event, name), manage)
    return event.model_copy(update=updates) if updates else event


def _with_managed_frame_item_ids(frame: str, manage: Callable[[str], str]) -> str:
    event: Final = loads_json_object(frame)
    updates: Final = None if event is None else _managed_stream_event_fields(event.get, manage)
    if event is None or not updates:
        return frame
    return json.dumps({**event, **updates}, separators=(",", ":"))


def _with_managed_page_ids(page: Mapping[str, object], manage: Callable[[str], str]) -> Mapping[str, object]:
    items: Final = as_object_list(page.get("data"))
    cursors: Final = {
        name: manage(cursor)
        for name in _INPUT_ITEMS_PAGE_CURSORS
        if isinstance(cursor := page.get(name), str) and cursor
    }
    return {**page, **({} if items is None else {"data": _with_managed_item_ids(items, manage)}), **cursors}


def _upstream_response_id(response_id: str) -> str:
    return ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(response_id)


def _names_the_same_response(response_id: str | None, original_response_id: str) -> bool:
    return response_id is not None and _upstream_response_id(response_id) == _upstream_response_id(original_response_id)


def _held_id_naming(response_id: str | None, held_ids: Mapping[str, str]) -> str | None:
    return next(
        (
            held_id
            for original_response_id, held_id in held_ids.items()
            if _names_the_same_response(response_id, original_response_id)
        ),
        None,
    )


def _id_sent_back(response: ResponsesAPIResponse | DeleteResponseResult, held_ids: Mapping[str, str]) -> str | None:
    held_id: Final = _held_id_naming(response.id, held_ids)
    if held_id is not None:
        return held_id
    return response.id if isinstance(response, DeleteResponseResult) else None


class ResponsesIDSecurity(CustomLogger):
    def __init__(
        self,
        general_settings_reader: Callable[[], Mapping[str, object]] = _proxy_general_settings,
        signing_key_reader: Callable[[], str | None] = _proxy_signing_key,
    ) -> None:
        self._general_settings_reader: Final = general_settings_reader
        self._signing_key_reader: Final = signing_key_reader

    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        addressed_id_field: Final = _ADDRESSED_RESPONSE_ID_FIELD_BY_CALL_TYPE.get(call_type)
        if addressed_id_field is None:
            return None
        request_data: Final = _REQUEST_DATA_ADAPTER.validate_python(data)
        authorized_data: Final = self._authorized_request_fields(request_data, call_type, user_api_key_dict)
        retained_id: Final = authorized_data.get(ADDRESSED_RESPONSE_ID_FIELD)
        addressed_id: Final = (
            retained_id if isinstance(retained_id, str) and retained_id else authorized_data.get(addressed_id_field)
        )
        if not isinstance(addressed_id, str) or not addressed_id:
            return {**authorized_data}
        return {
            **authorized_data,
            addressed_id_field: self.authorize_response_id(addressed_id, user_api_key_dict),
            ADDRESSED_RESPONSE_ID_FIELD: addressed_id,
        }

    def _authorized_request_fields(
        self,
        data: Mapping[str, object],
        call_type: str,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        match call_type:
            case "aresponses":
                compared: Final = {
                    **data,
                    **self._authorized_comparison_response_id_fields(data, user_api_key_dict),
                }
                continued: Final = {
                    **compared,
                    **self._authorized_extra_body_previous_response(compared, user_api_key_dict),
                }
                return {**continued, **self._authorized_input_fields(continued, user_api_key_dict)}
            case "acompact_responses":
                return {**data, **self._authorized_input_fields(data, user_api_key_dict)}
            case "alist_input_items":
                return {**data, **self._authorized_cursor_fields(data, user_api_key_dict)}
            case _:
                return data

    def authorized_input_item_ids(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        return {**data, **self._authorized_input_fields(data, user_api_key_dict)}

    def held_input_item_ids(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        held: Final = _input_fields_with(
            data, lambda item_id, references: self._held_item_id(item_id, references, user_api_key_dict)
        )
        return {**data, **held}

    def _authorized_input_fields(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        return _input_fields_with(
            data, lambda item_id, references: self._authorize_item_id(item_id, references, user_api_key_dict)
        )

    def _authorize_item_id(
        self,
        item_id: str,
        references_stored_item: bool,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> str | None:
        tagged: Final = _tagged_item_id(item_id)
        if tagged is not None:
            return self._resolved_tagged_item_id(tagged, references_stored_item, user_api_key_dict)
        if self._unmanaged_response_ids_allowed(user_api_key_dict):
            return item_id
        if references_stored_item:
            raise HTTPException(status_code=403, detail=_UNMANAGED_ITEM_ID_DETAIL)
        return None

    def _held_item_id(
        self,
        item_id: str,
        references_stored_item: bool,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> str | None:
        tagged: Final = _tagged_item_id(item_id)
        if tagged is None:
            return item_id
        return self._resolved_tagged_item_id(tagged, references_stored_item, user_api_key_dict)

    def _resolved_tagged_item_id(
        self,
        tagged: _TaggedItemId,
        references_stored_item: bool,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> str | None:
        if self._holds_item_id(tagged, user_api_key_dict):
            return tagged.raw_id
        if references_stored_item:
            raise HTTPException(status_code=403, detail=_FOREIGN_ITEM_ID_DETAIL)
        return None

    def _holds_item_id(self, tagged: _TaggedItemId, user_api_key_dict: "UserAPIKeyAuth") -> bool:
        signing_key: Final = self._get_signing_key()
        if (
            signing_key is None
            or user_api_key_dict.user_role in _PROXY_ADMIN_ROLES
            or self._general_settings_reader().get("disable_responses_id_security", False)
        ):
            return True
        caller: Final = _item_owner(user_api_key_dict)
        claimed: Final = _ItemOwner(
            owner_id=caller.owner_id if tagged.binds_owner else None,
            team_id=caller.team_id if tagged.binds_team else None,
        )
        return hmac.compare_digest(_item_id_tag(signing_key, tagged.raw_id, claimed), tagged.tag)

    def _authorized_cursor_fields(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        extra_query: Final = as_str_mapping(data.get("extra_query"))
        nested: Final[Mapping[str, str]] = (
            {} if extra_query is None else self._authorized_cursors(extra_query, user_api_key_dict)
        )
        return {
            **self._authorized_cursors(data, user_api_key_dict),
            **({} if extra_query is None or not nested else {"extra_query": {**extra_query, **nested}}),
        }

    def _authorized_cursors(
        self,
        fields: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, str]:
        return {
            name: self._authorized_cursor(cursor, user_api_key_dict)
            for name in _INPUT_ITEMS_REQUEST_CURSORS
            if isinstance(cursor := fields.get(name), str) and cursor
        }

    def _authorized_cursor(self, cursor: str, user_api_key_dict: "UserAPIKeyAuth") -> str:
        tagged: Final = _tagged_item_id(cursor)
        if tagged is None:
            return cursor
        if not self._holds_item_id(tagged, user_api_key_dict):
            raise HTTPException(status_code=403, detail=_FOREIGN_ITEM_ID_DETAIL)
        return tagged.raw_id

    def _authorized_extra_body_previous_response(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        extra_body: Final = as_str_mapping(data.get("extra_body"))
        previous_response_id: Final = None if extra_body is None else extra_body.get("previous_response_id")
        if extra_body is None or not isinstance(previous_response_id, str) or not previous_response_id:
            return {}
        authorized_id: Final = self.authorize_response_id(previous_response_id, user_api_key_dict)
        return {"extra_body": {**extra_body, "previous_response_id": authorized_id}}

    def _authorized_comparison_response_id_fields(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, object]:
        extra_body: Final = as_str_mapping(data.get("extra_body"))
        overriding_extra_body: Final = (
            extra_body if extra_body is not None and "prompt_cache_options" in extra_body else None
        )
        options: Final = as_str_mapping(
            data.get("prompt_cache_options")
            if overriding_extra_body is None
            else overriding_extra_body.get("prompt_cache_options")
        )
        requested_id: Final = None if options is None else options.get("comparison_response_id")
        if options is None or not isinstance(requested_id, str):
            return {}
        addressed_id: Final = self._comparison_addressed_id(
            requested_id, data.get(ADDRESSED_COMPARISON_RESPONSE_ID_FIELD)
        )
        authorized_options: Final = {
            **options,
            "comparison_response_id": self.authorize_response_id(addressed_id, user_api_key_dict),
        }
        authorized_field: Final[Mapping[str, object]] = (
            {"prompt_cache_options": authorized_options}
            if overriding_extra_body is None
            else {"extra_body": {**overriding_extra_body, "prompt_cache_options": authorized_options}}
        )
        return {**authorized_field, ADDRESSED_COMPARISON_RESPONSE_ID_FIELD: addressed_id}

    def _comparison_addressed_id(self, requested_id: str, retained_id: object) -> str:
        if (
            not isinstance(retained_id, str)
            or self._is_encrypted_response_id(requested_id)
            or not self._is_encrypted_response_id(retained_id)
        ):
            return requested_id
        original_response_id, _, _ = self._decrypt_response_id(retained_id)
        return retained_id if original_response_id == requested_id else requested_id

    def authorize_response_id(
        self,
        response_id: str,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> str:
        if self._is_encrypted_response_id(response_id):
            original_response_id, user_id, team_id = self._decrypt_response_id(response_id)
            self.check_user_access_to_response_id(user_id, team_id, user_api_key_dict)
            return original_response_id

        if self._unmanaged_response_ids_allowed(user_api_key_dict):
            return response_id

        raise HTTPException(status_code=403, detail=_UNMANAGED_RESPONSE_ID_DETAIL)

    def _unmanaged_response_ids_allowed(self, user_api_key_dict: "UserAPIKeyAuth") -> bool:
        general_settings: Final = self._general_settings_reader()

        if general_settings.get("disable_responses_id_security", False):
            return True
        if general_settings.get("allow_unmanaged_response_ids", False):
            return True
        if self._get_signing_key() is None:
            return True
        return user_api_key_dict.user_role in _PROXY_ADMIN_ROLES

    def check_user_access_to_response_id(
        self,
        response_id_user_id: str | None,
        response_id_team_id: str | None,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> bool:
        general_settings: Final = self._general_settings_reader()

        if (
            user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
            or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
        ):
            return True

        if not response_id_user_id and not response_id_team_id:
            if general_settings.get("disable_responses_id_security", False):
                return True
            raise HTTPException(status_code=403, detail="Forbidden. This response id has no associated owner")

        if response_id_user_id and response_id_user_id != _response_owner_id(user_api_key_dict):
            if general_settings.get("disable_responses_id_security", False):
                verbose_proxy_logger.debug(
                    "Responses ID Security is disabled. User %s is accessing response id %s which is not associated with them.",
                    user_api_key_dict.user_id,
                    response_id_user_id,
                )
                return True
            raise HTTPException(
                status_code=403,
                detail="Forbidden. The response id is not associated with the user, who this key belongs to. To disable this security feature, set general_settings::disable_responses_id_security to True in the config.yaml file.",
            )

        if response_id_team_id and response_id_team_id != user_api_key_dict.team_id:
            if general_settings.get("disable_responses_id_security", False):
                verbose_proxy_logger.debug(
                    "Responses ID Security is disabled. Response belongs to team %s but user %s is accessing it with team id %s.",
                    response_id_team_id,
                    user_api_key_dict.user_id,
                    user_api_key_dict.team_id,
                )
                return True
            raise HTTPException(
                status_code=403,
                detail="Forbidden. The response id is not associated with the team, who this key belongs to. To disable this security feature, set general_settings::disable_responses_id_security to True in the config.yaml file.",
            )

        return True

    def _is_encrypted_response_id(self, response_id: str) -> bool:
        split_result: Final = response_id.split("resp_")
        if len(split_result) < 2:
            return False

        remaining_string: Final = split_result[1]
        decrypted_value = decrypt_value_helper(value=remaining_string, key="response_id", return_original_value=True)

        if decrypted_value is None:
            return False

        return decrypted_value.startswith(SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value)

    def _decrypt_response_id(self, response_id: str) -> tuple[str, str | None, str | None]:
        """
        Returns:
         - original_response_id: the original response id
         - user_id: the user id
         - team_id: the team id
        """
        split_result: Final = response_id.split("resp_")
        if len(split_result) < 2:
            return response_id, None, None

        remaining_string: Final = split_result[1]
        decrypted_value = decrypt_value_helper(value=remaining_string, key="response_id", return_original_value=True)

        if decrypted_value is None:
            return response_id, None, None

        if decrypted_value.startswith(SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value):
            # Expected format: "litellm_proxy:responses_api:response_id:{response_id};user_id:{user_id}"
            parts: Final = decrypted_value.split(";")

            if len(parts) >= 2:
                # Extract response_id from "litellm_proxy:responses_api:response_id:{response_id}"
                response_id_part: Final = parts[0]
                original_response_id: Final = response_id_part.split("response_id:")[-1]

                # Extract user_id from "user_id:{user_id}"
                user_id_part: Final = parts[1]
                user_id: Final = user_id_part.split("user_id:")[-1]

                # Extract team_id from "team_id:{team_id}"
                team_id_part: Final = parts[2]
                team_id: Final = team_id_part.split("team_id:")[-1]

                return original_response_id, user_id, team_id
            else:
                # Fallback if format is unexpected
                return response_id, None, None
        return response_id, None, None

    def _get_signing_key(self) -> str | None:
        return self._signing_key_reader()

    def _encrypt_response_id(
        self,
        response: _ResponseObjectT,
        user_api_key_dict: "UserAPIKeyAuth",
        request_cache: dict[str, str] | None = None,
    ) -> _ResponseObjectT:
        encrypt: Final = self._response_id_encrypter(user_api_key_dict, request_cache)
        return response if encrypt is None else _rewrite_advertised_id(response, encrypt)

    def _response_id_encrypter(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        request_cache: dict[str, str] | None,
    ) -> Callable[[str], str] | None:
        signing_key: Final = self._get_signing_key()
        if signing_key is None:
            verbose_proxy_logger.debug(
                "Response ID encryption is enabled but no signing key is configured. "
                "Please set LITELLM_SALT_KEY environment variable or configure a master_key. "
                "Skipping response ID encryption. "
                "See: https://docs.litellm.ai/docs/proxy/prod#5-set-litellm-salt-key"
            )
            return None

        def encrypt(original_id: str) -> str:
            cached: Final = request_cache.get(original_id) if request_cache is not None else None
            if cached is not None:
                return cached

            managed_id: Final = SpecialEnums.LITELLM_MANAGED_RESPONSE_API_RESPONSE_ID_COMPLETE_STR.value.format(
                original_id,
                _response_owner_id(user_api_key_dict) or "",
                user_api_key_dict.team_id or "",
            )
            encrypted_id: Final = f"resp_{encrypt_value_helper(value=managed_id)}"
            if request_cache is not None:
                request_cache[original_id] = encrypted_id
            return encrypted_id

        return encrypt

    def _item_id_tagger(self, user_api_key_dict: "UserAPIKeyAuth") -> Callable[[str], str] | None:
        signing_key: Final = self._get_signing_key()
        owner: Final = _item_owner(user_api_key_dict)
        flag: Final = _BINDING_FLAGS.get((owner.owner_id is not None, owner.team_id is not None))
        if signing_key is None or flag is None or self._unmanaged_response_ids_allowed(user_api_key_dict):
            return None

        def tag(raw_item_id: str) -> str:
            return f"{raw_item_id}{_ITEM_ID_TAG_SEPARATOR}{flag}{_item_id_tag(signing_key, raw_item_id, owner)}"

        return tag

    def websocket_frame_item_id_tagger(self, user_api_key_dict: "UserAPIKeyAuth") -> Callable[[str], str] | None:
        manage: Final = self._item_id_tagger(user_api_key_dict)
        if manage is None:
            return None

        def tag_frame(frame: str) -> str:
            return _with_managed_frame_item_ids(frame, manage)

        return tag_frame

    def _streamed_item_id_tagger(self, user_api_key_dict: "UserAPIKeyAuth") -> Callable[[str], str] | None:
        if not _streams_response_ids(user_api_key_dict.request_route):
            return None
        return self._item_id_tagger(user_api_key_dict)

    def _streamed_response_id_advertiser(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        request_data: Mapping[str, object],
    ) -> Callable[[str], str] | None:
        if not _streams_response_ids(user_api_key_dict.request_route):
            return None
        if self._general_settings_reader().get("disable_responses_id_security", False):
            return None
        encrypt: Final = self._response_id_encrypter(user_api_key_dict, request_cache={})
        if encrypt is None:
            return None
        logging_obj: Final = request_data.get("litellm_logging_obj")
        held_ids: Final = self._ids_the_caller_holds(request_data.get(ADDRESSED_RESPONSE_ID_FIELD))

        def advertise(original_id: str) -> str:
            logged_id: Final = encrypt(original_id)
            if isinstance(logging_obj, LiteLLMLoggingObj):
                logging_obj.client_facing_response_id = logged_id
            return _held_id_naming(original_id, held_ids) or logged_id

        return advertise

    def _ids_the_caller_holds(self, addressed_id: object) -> Mapping[str, str]:
        if not isinstance(addressed_id, str) or not self._is_encrypted_response_id(addressed_id):
            return _NO_HELD_IDS
        original_response_id, _, _ = self._decrypt_response_id(addressed_id)
        return MappingProxyType({original_response_id: addressed_id})

    def _advertised_response(
        self,
        response: _AddressedResultT,
        user_api_key_dict: "UserAPIKeyAuth",
        request_data: Mapping[str, object],
    ) -> _AddressedResultT:
        sent_back_id: Final = _id_sent_back(
            response, self._ids_the_caller_holds(request_data.get(ADDRESSED_RESPONSE_ID_FIELD))
        )
        logged_response: Final = self._encrypt_response_id(response, user_api_key_dict, request_cache=None)
        advertised: Final = (
            logged_response if sent_back_id is None else logged_response.model_copy(update={"id": sent_back_id})
        )
        return self._with_managed_output_item_ids(advertised, user_api_key_dict)

    def _with_managed_output_item_ids(
        self,
        response: _AddressedResultT,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> _AddressedResultT:
        output: Final = as_object_list(attribute_or_none(response, "output"))
        if not isinstance(response, ResponsesAPIResponse) or not output:
            return response
        manage: Final = self._item_id_tagger(user_api_key_dict)
        if manage is None:
            return response
        return response.model_copy(update={"output": _with_managed_item_ids(output, manage)})

    def _listed_input_items(
        self,
        response: LLMResponseTypes,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> LLMResponseTypes | Mapping[str, object]:
        page: Final = _response_payload(response) if _lists_input_items(user_api_key_dict.request_route) else None
        manage: Final = None if page is None else self._item_id_tagger(user_api_key_dict)
        if page is None or manage is None:
            return response
        return _with_managed_page_ids(page, manage)

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
        response: LLMResponseTypes,
    ) -> LLMResponseTypes | Mapping[str, object]:
        general_settings: Final = self._general_settings_reader()

        if general_settings.get("disable_responses_id_security", False):
            return response
        if isinstance(response, ResponsesAPIResponse | DeleteResponseResult):
            return self._advertised_response(response, user_api_key_dict, data)
        return self._listed_input_items(response, user_api_key_dict)

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: "UserAPIKeyAuth", response: AsyncIterable[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        advertise: Final = self._streamed_response_id_advertiser(user_api_key_dict, request_data)
        manage_item_id: Final = self._streamed_item_id_tagger(user_api_key_dict)
        async for chunk in response:
            yield _advertised_chunk(chunk, advertise, manage_item_id)


def _advertised_chunk(
    chunk: object,
    advertise: Callable[[str], str] | None,
    manage_item_id: Callable[[str], str] | None,
) -> object:
    if not isinstance(chunk, BaseLiteLLMOpenAIResponseObject):
        return chunk
    advertised: Final = chunk if advertise is None else _rewrite_advertised_id(chunk, advertise)
    return advertised if manage_item_id is None else _with_managed_stream_item_ids(advertised, manage_item_id)


def decrypted_response_id(response_id: str) -> str:
    """The id a client-facing response id stands for, the same for every encryption of one response."""
    original_response_id, _, _ = ResponsesIDSecurity()._decrypt_response_id(response_id)
    return original_response_id

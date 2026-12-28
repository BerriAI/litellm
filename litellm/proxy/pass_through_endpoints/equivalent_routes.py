"""The other paths a built-in provider pass-through serves the same upstream resource under.

A deny entry naming any of them refuses the request. They never grant anything.
"""

import re
from collections.abc import Mapping
from itertools import product
from typing import Final

import httpx

from litellm.llms.base_llm.passthrough.transformation import strip_leading_model_segment
from litellm.llms.vertex_ai.common_utils import construct_target_url
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    BaseOpenAIPassThroughHandler,
    is_azure_router_model_group,
    openai_passthrough_base_url,
)
from litellm.types.utils import LlmProviders

_VERTEX_PREFIXES: Final = ("/vertex_ai", "/vertex-ai")
_VERTEX_PATH: Final = re.compile(
    r"(?P<version>/v\d\w*)?(?P<scope>/projects/[^/]+/locations/[^/]+)?(?P<resource>/.*)", re.DOTALL
)


def _openai_target_path(subpath: str) -> str:
    base: Final = openai_passthrough_base_url()
    target: Final = BaseOpenAIPassThroughHandler.target_url(subpath.lstrip("/"), base, LlmProviders.OPENAI)
    return httpx.URL(target).path.removeprefix(httpx.URL(base).path.rstrip("/").removesuffix("/v1"))


def _openai_paths(subpath: str) -> tuple[str, ...]:
    target: Final = _openai_target_path(subpath)
    unversioned: Final = target.removeprefix("/v1")
    return (target, unversioned) if _openai_target_path(unversioned) == target else (target,)


def _vertex_paths(subpath: str) -> tuple[str, ...]:
    target: Final = construct_target_url(
        base_url="https://aiplatform.googleapis.com/",
        requested_route=subpath,
        vertex_location=None,
        vertex_project=None,
    ).path
    parts: Final = _VERTEX_PATH.fullmatch(target)
    if parts is None:
        return (target,)
    version, scope, resource = parts.group("version") or "", parts.group("scope") or "", parts["resource"]
    return (target, f"{scope}{resource}", f"{version}{resource}", resource)


def _vertex_routes(subpath: str) -> tuple[str, ...]:
    section: Final = "/discovery" if subpath.startswith("/discovery/") else ""
    paths: Final = (subpath, *(f"{section}{path}" for path in _vertex_paths(subpath.removeprefix(section))))
    return tuple(f"{prefix}{path}" for prefix, path in product(_VERTEX_PREFIXES, paths))


def _azure_path(subpath: str) -> str:
    from litellm.proxy.proxy_server import llm_router  # noqa: PLC0415  # runtime global

    model_group: Final = subpath.lstrip("/").partition("/")[0]
    if not is_azure_router_model_group(llm_router, model_group):
        return subpath
    return f"/{strip_leading_model_segment(subpath, (model_group,))}"


def _served_routes(route: str, headers: Mapping[str, str]) -> tuple[str, ...]:
    prefix: Final = f"/{route.lstrip('/').partition('/')[0]}"
    subpath: Final = route.removeprefix(prefix)
    match prefix:
        case "/comprehendmedical" | "/transcribe" if not subpath.strip("/"):
            return (f"{prefix}/{headers.get('x-amz-target', '').partition('.')[2]}",)
        case _ if not subpath:
            return ()
        case "/openai" | "/openai_passthrough":
            return tuple(f"{prefix}{path}" for path in _openai_paths(subpath))
        case "/vertex_ai" | "/vertex-ai":
            return _vertex_routes(subpath)
        case "/azure" | "/azure_ai":
            return (f"{prefix}{_azure_path(subpath)}",)
        case "/deepgram":
            unversioned: Final = subpath.removeprefix("/v1")
            return (f"{prefix}{unversioned}", f"{prefix}/v1{unversioned}")
        case _:
            return ()


def equivalent_routes(route: str, headers: Mapping[str, str]) -> tuple[str, ...]:
    try:
        return _served_routes(route, headers)
    except httpx.InvalidURL:
        return ()

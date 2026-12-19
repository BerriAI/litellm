from litellm.proxy._types import CommonProxyErrors
from litellm.proxy.list_api.common import PROBLEM_TYPE_BASE, ManagementProblem
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail


def _problem(slug: str, title: str, status: int, detail: str) -> ManagementProblem:
    return ManagementProblem(
        ProblemDetail(type=f"{PROBLEM_TYPE_BASE}{slug}", title=title, status=status, detail=detail)
    )


def only_proxy_admins() -> ManagementProblem:
    return _problem("forbidden", "Forbidden", 403, "Only proxy admins can manage roles.")


def roles_unavailable() -> ManagementProblem:
    return _problem(
        "roles-unavailable", "Roles unavailable", 503, "LiteLLM could not reach the stored roles. Try again."
    )


def no_database() -> ManagementProblem:
    return _problem("roles-unavailable", "Roles unavailable", 503, CommonProxyErrors.db_not_connected_error.value)

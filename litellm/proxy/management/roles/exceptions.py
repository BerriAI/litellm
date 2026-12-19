from collections.abc import Iterable
from typing import Final

from typing_extensions import assert_never

from litellm.proxy._types import CommonProxyErrors
from litellm.proxy.list_api.common import PROBLEM_TYPE_BASE, ManagementProblem
from litellm.repositories.role_repository import RoleWriteRefusal
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail


def _problem(slug: str, title: str, status: int, detail: str) -> ManagementProblem:
    return ManagementProblem(
        ProblemDetail(type=f"{PROBLEM_TYPE_BASE}{slug}", title=title, status=status, detail=detail)
    )


def only_proxy_admins() -> ManagementProblem:
    return _problem("forbidden", "Forbidden", 403, "Only proxy admins can manage roles.")


def license_needed() -> ManagementProblem:
    return _problem(
        "enterprise-license-required",
        "Enterprise license required",
        403,
        f"Granting roles is an enterprise feature. {CommonProxyErrors.not_premium_user.value}",
    )


def roles_unavailable() -> ManagementProblem:
    return _problem(
        "roles-unavailable", "Roles unavailable", 503, "LiteLLM could not reach the stored roles. Try again."
    )


def no_database() -> ManagementProblem:
    return _problem("roles-unavailable", "Roles unavailable", 503, CommonProxyErrors.db_not_connected_error.value)


def user_not_found(user_id: str) -> ManagementProblem:
    return _problem("user-not-found", "User not found", 404, f"No user has the id '{user_id}'.")


def role_not_found(role_id: str) -> ManagementProblem:
    return _problem("role-not-found", "Role not found", 404, f"No role has the id '{role_id}'.")


def built_in_role(role_id: str) -> ManagementProblem:
    return _problem(
        "built-in-role",
        "Built-in role",
        400,
        f"'{role_id}' ships with LiteLLM and cannot be changed. Create a role with the permissions you want.",
    )


def unknown_permissions(names: Iterable[str]) -> ManagementProblem:
    listed: Final = ", ".join(sorted(names))
    return _problem("unknown-permission", "Unknown permission", 400, f"This version does not know: {listed}.")


def name_taken(name: str) -> ManagementProblem:
    return _problem("role-name-taken", "Role name taken", 409, f"A role named '{name}' already exists.")


def refused(refusal: RoleWriteRefusal, role_id: str, name: str = "") -> ManagementProblem:
    match refusal:
        case RoleWriteRefusal.NOT_FOUND:
            return role_not_found(role_id)
        case RoleWriteRefusal.STALE_VERSION:
            return _problem(
                "role-changed",
                "Role changed",
                409,
                "This role changed while you were editing it. Reload it and try again.",
            )
        case RoleWriteRefusal.IN_USE:
            return _problem("role-in-use", "Role in use", 409, "Users still hold this role. Remove it from them first.")
        case RoleWriteRefusal.NAME_TAKEN:
            return name_taken(name)
        case _:
            assert_never(refusal)

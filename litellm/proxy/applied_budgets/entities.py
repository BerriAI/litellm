"""How an entity is named on an applied budget: its type, and its table's primary key."""

from typing import Final, Literal, TypeAlias

from typing_extensions import LiteralString

EntityType: TypeAlias = Literal[
    "key",
    "user",
    "team",
    "team_member",
    "organization",
    "organization_member",
    "project",
    "tag",
    "model_access_group",
    "end_user",
    "agent",
]

MOVE_KEY_BUDGETS_SQL: Final[LiteralString] = """
UPDATE "LiteLLM_AppliedBudget" SET entity_id = $2 WHERE entity_type = 'key' AND entity_id = $1
"""


def compound_entity_id(first: str, second: str) -> str:
    """The id of an entity whose primary key has two columns. The length keeps ids that contain a separator
    apart, and SQL builds the same text with ``length(a) || ':' || a || ':' || b``."""
    return f"{len(first)}:{first}:{second}"

from pydantic import BaseModel, ConfigDict


class HeldRole(BaseModel):
    """One role a user holds. ``permissions`` is None when the role has no row: it is built in, or was deleted."""

    model_config = ConfigDict(frozen=True)

    role_id: str
    permissions: tuple[str, ...] | None

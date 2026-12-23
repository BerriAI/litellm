from typing import Final

import sqlalchemy as sa
from alembic import op

revision: Final = "0005"
down_revision: Final = "0004"
branch_labels: Final = None
depends_on: Final = None

_RESOURCES: Final = ("control_plane_fleet_teams", "control_plane_fleet_models", "control_plane_fleet_keys")
_TARGETS: Final = (
    "control_plane_fleet_team_dataplanes",
    "control_plane_fleet_model_dataplanes",
    "control_plane_fleet_key_dataplanes",
)
_UNMANAGED: Final = (
    ("control_plane_fleet_model_dataplanes", "control_plane_fleet_models", "fleet_model_id"),
    ("control_plane_fleet_key_dataplanes", "control_plane_fleet_keys", "fleet_key_id"),
)


def upgrade() -> None:
    for resources in _RESOURCES:
        op.add_column(resources, sa.Column("deleted", sa.Boolean(), nullable=False, server_default=sa.false()))
    for targets in _TARGETS:
        op.add_column(targets, sa.Column("retired", sa.Boolean(), nullable=False, server_default=sa.false()))
    for targets, resources, link in _UNMANAGED:
        op.execute(sa.text(f"DELETE FROM {targets} WHERE managed IS FALSE"))
        op.execute(
            sa.text(f"DELETE FROM {resources} WHERE NOT EXISTS (SELECT 1 FROM {targets} WHERE {link} = {resources}.id)")
        )
        op.drop_column(targets, "managed")


def downgrade() -> None:
    for targets, _, _ in _UNMANAGED:
        op.add_column(targets, sa.Column("managed", sa.Boolean(), nullable=False, server_default=sa.true()))
        op.execute(sa.text(f"UPDATE {targets} SET managed = NOT retired"))
    for targets in _TARGETS:
        op.drop_column(targets, "retired")
    for resources in _RESOURCES:
        op.drop_column(resources, "deleted")

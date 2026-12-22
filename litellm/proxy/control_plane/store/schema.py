from typing import Final

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, MetaData, Table, Text, UniqueConstraint, false, func
from sqlalchemy.dialects.postgresql import JSONB

metadata: Final = MetaData()
dataplanes: Final = Table(
    "control_plane_dataplanes",
    metadata,
    Column("id", Text, primary_key=True),
    Column("spec", JSONB, nullable=False),
    Column("revision", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_by", Text, nullable=False),
)
roles: Final = Table(
    "control_plane_roles",
    metadata,
    Column("name", Text, primary_key=True),
    Column("scopes", JSONB, nullable=False),
    Column("inherits", JSONB, nullable=False),
    Column("revision", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_by", Text, nullable=False),
)
fleet_teams: Final = Table(
    "control_plane_fleet_teams",
    metadata,
    Column("id", Text, primary_key=True),
    Column("team_alias", Text, nullable=False),
    Column("desired", JSONB(none_as_null=True)),
    Column("revision", Text, nullable=False),
    Column("updated_by", Text, nullable=False),
    Column("deleted", Boolean, nullable=False, server_default=false()),
)
fleet_team_dataplanes: Final = Table(
    "control_plane_fleet_team_dataplanes",
    metadata,
    Column("fleet_team_id", Text, ForeignKey("control_plane_fleet_teams.id"), primary_key=True),
    Column("dataplane_id", Text, primary_key=True),
    Column("dataplane_url", Text, nullable=False),
    Column("team_id", Text, nullable=False),
    Column("applied_revision", Text),
    Column("attempted_revision", Text),
    Column("last_error", Text),
    Column("unreachable", Boolean, nullable=False, server_default=false()),
    Column("retired", Boolean, nullable=False, server_default=false()),
    UniqueConstraint("dataplane_id", "team_id"),
)

fleet_models: Final = Table(
    "control_plane_fleet_models",
    metadata,
    Column("id", Text, primary_key=True),
    Column("model_name", Text, nullable=False),
    Column("desired", JSONB(none_as_null=True)),
    Column("revision", Text, nullable=False),
    Column("updated_by", Text, nullable=False),
    Column("deleted", Boolean, nullable=False, server_default=false()),
)

fleet_model_dataplanes: Final = Table(
    "control_plane_fleet_model_dataplanes",
    metadata,
    Column("fleet_model_id", Text, ForeignKey("control_plane_fleet_models.id"), primary_key=True),
    Column("dataplane_id", Text, primary_key=True),
    Column("dataplane_url", Text, nullable=False),
    Column("model_id", Text, nullable=False),
    Column("adopted", Boolean, nullable=False),
    Column("ownership_marker", Text),
    Column("applied_revision", Text),
    Column("attempted_revision", Text),
    Column("last_error", Text),
    Column("unreachable", Boolean, nullable=False, server_default=false()),
    Column("retired", Boolean, nullable=False, server_default=false()),
    UniqueConstraint("dataplane_id", "model_id"),
)

fleet_keys: Final = Table(
    "control_plane_fleet_keys",
    metadata,
    Column("id", Text, primary_key=True),
    Column("key_alias", Text, nullable=False),
    Column("desired", JSONB(none_as_null=True)),
    Column("revision", Text, nullable=False),
    Column("updated_by", Text, nullable=False),
    Column("deleted", Boolean, nullable=False, server_default=false()),
)

fleet_key_dataplanes: Final = Table(
    "control_plane_fleet_key_dataplanes",
    metadata,
    Column("fleet_key_id", Text, ForeignKey("control_plane_fleet_keys.id"), primary_key=True),
    Column("dataplane_id", Text, primary_key=True),
    Column("dataplane_url", Text, nullable=False),
    Column("key_id", Text, nullable=False),
    Column("applied_revision", Text),
    Column("attempted_revision", Text),
    Column("last_error", Text),
    Column("unreachable", Boolean, nullable=False, server_default=false()),
    Column("retired", Boolean, nullable=False, server_default=false()),
    UniqueConstraint("dataplane_id", "key_id"),
)

FLEET_TABLES: Final = (
    (fleet_teams, fleet_team_dataplanes, fleet_team_dataplanes.c.fleet_team_id),
    (fleet_models, fleet_model_dataplanes, fleet_model_dataplanes.c.fleet_model_id),
    (fleet_keys, fleet_key_dataplanes, fleet_key_dataplanes.c.fleet_key_id),
)

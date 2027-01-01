# stdlib imports
import functools
import inspect
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol, get_args

# third party imports
import click
import rich
import yaml
from pydantic import AllowInfNan, ConfigDict, JsonValue, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypeAliasType, TypedDict

from litellm.litellm_core_utils.core_helpers import (
    SupportsGet,
    as_object_list,
    float_of,
    iter_items,
    json_contains,
    require_attributes,
    require_get,
    subscript,
)
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker

# local imports
from ... import Client
from ...exceptions import UnauthorizedError
from ._cli_context import cli_context_values
from .auth import joined_names
from .auto_sign_in import SignInOnUnauthorizedGroup

_DECODED_YAML: Final = TypeAdapter(object)

if TYPE_CHECKING:
    from rich.console import JustifyMethod


class _ModelInfoColumnConfig(TypedDict):
    """Rendering config for one column of the ``models info`` table."""

    header: ReadOnly[str]
    style: ReadOnly[str]
    justify: NotRequired[ReadOnly["JustifyMethod"]]
    get_value: ReadOnly[Callable[[SupportsGet], str]]


@dataclass
class ModelYamlInfo:
    model_name: str
    model_params: Mapping[str, object]
    model_info: Mapping[str, object]
    model_id: str
    access_groups: object
    provider: str

    @property
    def access_groups_str(self) -> str:
        return joined_names(self.access_groups) if self.access_groups else ""


def _get_model_info_obj_from_yaml(model: Mapping[str, Any], model_id: str) -> ModelYamlInfo:
    """Extract model info from a model dict and return as ModelYamlInfo dataclass."""
    model_name: Final[str] = model["model_name"]
    model_params: Final = _DECODED_YAML.validate_python(model["litellm_params"])
    model_info: Final = _DECODED_YAML.validate_python(model.get("model_info", {}))
    access_groups: Final = require_get(model_info).get("access_groups", [])
    provider: Final = model_id.split("/", 1)[0] if "/" in model_id else model_id
    return ModelYamlInfo(
        model_name=model_name,
        model_params=model_params,  # pyright: ignore[reportArgumentType]  # main kept the raw YAML value
        model_info=model_info,  # pyright: ignore[reportArgumentType]  # main kept the raw YAML value
        model_id=model_id,
        access_groups=access_groups,
        provider=provider,
    )


def _str_field(model: SupportsGet, key: str, default: str) -> str:
    return str(model.get(key, default))


class _IsoDatetimeText(Protocol):
    def replace(self, old: str, new: str, /) -> str: ...


def format_iso_datetime_str(iso_datetime_str: object) -> str:
    """Format an ISO format datetime string to human-readable date with minute resolution."""
    if not iso_datetime_str:
        return ""
    try:
        # Parse ISO format datetime string
        dt: Final = datetime.fromisoformat(
            require_attributes(iso_datetime_str, _IsoDatetimeText, "replace").replace("Z", "+00:00")
        )
        return dt.strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(iso_datetime_str)


def format_timestamp(timestamp: int | None) -> str:
    """Format a Unix timestamp (integer) to human-readable date with minute resolution."""
    if timestamp is None:
        return ""
    try:
        dt: Final = datetime.fromtimestamp(timestamp)
        return dt.strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(timestamp)


def format_cost_per_1k_tokens(cost: object) -> str:
    """Format a per-token cost to cost per 1000 tokens."""
    if cost is None:
        return ""
    try:
        # Convert string to float if needed
        cost_float: Final = float_of(cost)
        # Multiply by 1000 and format to 4 decimal places
        return f"${cost_float * 1000:.4f}"
    except (TypeError, ValueError):
        return str(cost)


def create_client(ctx: click.Context) -> Client:
    """Helper function to create a client from context."""
    context: Final = cli_context_values(ctx)
    return Client(base_url=context["base_url"], api_key=context["api_key"])


@click.group(cls=SignInOnUnauthorizedGroup)
def models() -> None:
    """Manage models on your LiteLLM proxy server"""


@models.command("list")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format (table or json)",
)
@click.option(
    "--sort/--no-sort", default=True, help="Sort alphabetically by ID (case-insensitive). Enabled by default."
)
@click.pass_context
def list_models(ctx: click.Context, output_format: Literal["table", "json"], sort: bool) -> None:
    """List all available models alphabetically, or use --no-sort for proxy order."""
    client: Final = create_client(ctx)
    models_list: Final = as_object_list(client.models.list())
    assert models_list is not None
    ordered_models: Final = (
        sorted(models_list, key=lambda model: _str_field(require_get(model), "id", "").casefold())
        if sort
        else models_list
    )

    if output_format == "json":
        rich.print_json(data=ordered_models)
    else:  # table format
        table: Final = rich.table.Table(title="Available Models")

        # Add columns based on the data structure
        table.add_column("ID", style="cyan")
        table.add_column("Object", style="green")
        table.add_column("Created", style="magenta")
        table.add_column("Owned By", style="yellow")

        # Add rows
        for model in ordered_models:
            entry = require_get(model)
            created = entry.get("created")
            # Convert string timestamp to integer if needed
            if isinstance(created, str) and created.isdigit():
                created = int(created)

            table.add_row(
                _str_field(entry, "id", ""),
                _str_field(entry, "object", "model"),
                (format_timestamp(created) if isinstance(created, int) else format_iso_datetime_str(created)),
                _str_field(entry, "owned_by", ""),
            )

        rich.print(table)


@models.command("delete")
@click.argument("model-id")
@click.pass_context
def delete_model(ctx: click.Context, model_id: str) -> None:
    """Delete a model from the proxy"""
    client: Final = create_client(ctx)
    result: Final = client.models.delete(model_id=model_id)
    rich.print_json(data=result)


@models.command("get")
@click.option("--id", "model_id", help="ID of the model to retrieve")
@click.option("--name", "model_name", help="Name of the model to retrieve")
@click.pass_context
def get_model(ctx: click.Context, model_id: str | None, model_name: str | None) -> None:
    """Get information about a specific model"""
    if not model_id and not model_name:
        raise click.UsageError("Either --id or --name must be provided")

    client: Final = create_client(ctx)
    result: Final = client.models.get(model_id=model_id, model_name=model_name)
    rich.print_json(data=result)


@models.command("info")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format (table or json)",
)
@click.option(
    "--columns",
    "columns",
    default="public_model,upstream_model,updated_at",
    help="Comma-separated list of columns to display. Valid columns: public_model, upstream_model, credential_name, created_at, updated_at, id, input_cost, output_cost. Default: public_model,upstream_model,updated_at",
)
@click.pass_context
def get_models_info(ctx: click.Context, output_format: Literal["table", "json"], columns: str) -> None:
    """Get detailed information about all models"""
    client: Final = create_client(ctx)
    models_info: Final = client.models.info()
    assert as_object_list(models_info) is not None

    if output_format == "json":
        rich.print_json(data=models_info)
    else:  # table format
        table: Final = rich.table.Table(title="Models Information")

        # Define all possible columns with their configurations
        column_configs: Final[dict[str, _ModelInfoColumnConfig]] = {
            "public_model": {
                "header": "Public Model",
                "style": "cyan",
                "get_value": lambda m: str(m.get("model_name", "")),
            },
            "upstream_model": {
                "header": "Upstream Model",
                "style": "green",
                "get_value": lambda m: str(require_get(m.get("litellm_params", {})).get("model", "")),
            },
            "credential_name": {
                "header": "Credential Name",
                "style": "yellow",
                "get_value": lambda m: str(require_get(m.get("litellm_params", {})).get("litellm_credential_name", "")),
            },
            "created_at": {
                "header": "Created At",
                "style": "magenta",
                "get_value": lambda m: format_iso_datetime_str(require_get(m.get("model_info", {})).get("created_at")),
            },
            "updated_at": {
                "header": "Updated At",
                "style": "magenta",
                "get_value": lambda m: format_iso_datetime_str(require_get(m.get("model_info", {})).get("updated_at")),
            },
            "id": {
                "header": "ID",
                "style": "blue",
                "get_value": lambda m: str(require_get(m.get("model_info", {})).get("id", "")),
            },
            "input_cost": {
                "header": "Input Cost",
                "style": "green",
                "justify": "right",
                "get_value": lambda m: format_cost_per_1k_tokens(
                    require_get(m.get("model_info", {})).get("input_cost_per_token")
                ),
            },
            "output_cost": {
                "header": "Output Cost",
                "style": "green",
                "justify": "right",
                "get_value": lambda m: format_cost_per_1k_tokens(
                    require_get(m.get("model_info", {})).get("output_cost_per_token")
                ),
            },
        }

        # Add requested columns
        requested_columns: Final = [col.strip() for col in columns.split(",")]
        for col_name in requested_columns:
            if col_name in column_configs:
                config = column_configs[col_name]
                table.add_column(
                    config["header"],
                    style=config["style"],
                    justify=config.get("justify", "left"),
                )
            else:
                click.echo(f"Warning: Unknown column '{col_name}'", err=True)

        # Add rows with only the requested columns
        for model in iter_items(models_info):
            row_values = list[str]()
            for col_name in requested_columns:
                if col_name in column_configs:
                    row_values.append(column_configs[col_name]["get_value"](require_get(model)))
            if row_values:
                table.add_row(*row_values)

        rich.print(table)


def _scalar_type(annotation: object) -> type[int] | type[float] | type[bool] | None:
    kinds: Final = [kind for kind in get_args(annotation) if kind is not type(None)]
    return kinds[0] if len(kinds) == 1 and kinds[0] in (int, float, bool) else None


@functools.cache
def _chat_params() -> Mapping[str, object]:
    """Read on first use, since importing litellm.completion starts the whole SDK"""
    import litellm

    return {name: parameter.annotation for name, parameter in inspect.signature(litellm.completion).parameters.items()}


@functools.cache
def _scalar_adapter(kind: type[int] | type[float] | type[bool]) -> TypeAdapter[int | float | bool]:
    return TypeAdapter[int | float | bool](kind, config=ConfigDict(allow_inf_nan=False))


_ROUTER_TEXT_PARAMS: Final = frozenset(
    {
        "vertex_ai_project",
        "vertex_ai_location",
        "vertex_ai_credentials",
        "azure_authority_host",
        "azure_credential",
        "azure_federated_token_file",
        "azure_ad_token_provider",
        "req_format",
    }
)
_PARAM_HELP: Final = (
    "Model parameters in key=value format (can be specified multiple times). "
    "A number, true/false, or JSON list or object is sent as that type unless the parameter takes text. "
    "A JSON list or object still goes out parsed for a chat parameter that also takes one, like tool_choice. "
    "Digits with a leading zero, like 0042, stay text unless the parameter takes only a number, like max_tokens or rpm, "
    """and so does any value in double quotes, which are removed, like -p guardrailVersion='"1"'. """
    "A parameter litellm does not declare whose name reads as a secret, like token, keeps its text, JSON included, "
    "except true and false, which go out as booleans. "
    "A true/false chat parameter, like store, also takes os.environ/NAME, which the proxy reads when it loads the model. "
    "A bare null is refused"
)
_ADD_PARAM_HELP: Final = f"-p model=<provider>/<model>, the upstream model, is required. {_PARAM_HELP}"


FiniteJsonValue = TypeAliasType(
    "FiniteJsonValue",
    "list[FiniteJsonValue] | dict[str, FiniteJsonValue] | str | bool | int | Annotated[float, AllowInfNan(False)] | None",
)
_JSON: Final = TypeAdapter[JsonValue](FiniteJsonValue)
_SECRETS: Final = SensitiveDataMasker(split_camel_case=True)


def _json_container(value: str) -> JsonValue | None:
    if not value.startswith(("[", "{")):
        return None
    try:
        return _JSON.validate_json(value)
    except ValidationError:
        return None


def _container_or_text(value: str) -> JsonValue:
    container: Final = _json_container(value)
    return value if container is None else container


def _admits_text(annotation: object) -> bool:
    return annotation is str or str in get_args(annotation)


def _takes_only_text(annotation: object) -> bool:
    kinds: Final = frozenset[object](get_args(annotation)) - {type(None)}
    return kinds <= {str} if kinds else annotation is str


def _structured_value(annotation: object, value: str) -> JsonValue:
    if value in ("true", "false") and bool in get_args(annotation):
        return value == "true"
    return _container_or_text(value)


def _undeclared_value(value: str) -> JsonValue:
    try:
        return _JSON.validate_json(value)
    except ValidationError:
        return value


def _secret_value(value: str) -> JsonValue:
    return value == "true" if value in ("true", "false") else value


def _takes_text_value(name: str) -> bool:
    if name in _ROUTER_TEXT_PARAMS:
        return True
    from litellm.types.router import updateLiteLLMParams

    declared: Final = updateLiteLLMParams.model_fields.get(name)
    if declared is not None:
        return _admits_text(declared.annotation)
    return _admits_text(_chat_params().get(name, str))


def _null_refusal(name: str) -> str:
    refusal: Final = f"--param {name}=null is not supported, so leave it out"
    offers_text: Final = name != "model" and _takes_text_value(name)
    return f"{refusal}, or send the text null with -p {name}='\"null\"'" if offers_text else refusal


def _typed_param_value(name: str, value: str) -> JsonValue:
    """The proxy converts the params it declares and stores the rest as sent, so those need their type here"""
    if len(value) > 1 and value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.strip() == "null":
        raise click.UsageError(_null_refusal(name))
    if name in _ROUTER_TEXT_PARAMS:
        return value
    from litellm.types.router import updateLiteLLMParams

    declared: Final = updateLiteLLMParams.model_fields.get(name)
    if declared is not None:
        return value if _admits_text(declared.annotation) else _container_or_text(value)
    chat_params: Final = _chat_params()
    if name not in chat_params:
        return _secret_value(value) if _SECRETS.is_sensitive_key(name) else _undeclared_value(value)
    annotation: Final = chat_params[name]
    kind: Final = _scalar_type(annotation)
    if kind is None:
        return value if _takes_only_text(annotation) else _structured_value(annotation, value)
    if kind is bool and value.startswith("os.environ/"):
        return value
    try:
        return _scalar_adapter(kind).validate_python(value)
    except ValidationError:
        raise click.UsageError(f"--param {name}={value} is not a valid value for {name}") from None


def _key_value(option: str, raw: str) -> tuple[str, str]:
    name, separator, value = raw.partition("=")
    if not separator:
        raise click.UsageError(f"{option} {raw} needs key=value")
    return name, value


def _typed_params(param: tuple[str, ...]) -> Mapping[str, JsonValue]:
    return {name: _typed_param_value(name, value) for name, value in (_key_value("--param", p) for p in param)}


@models.command("add")
@click.argument("model-name")
@click.option(
    "--param",
    "-p",
    multiple=True,
    help=_ADD_PARAM_HELP,
)
@click.option(
    "--info",
    "-i",
    multiple=True,
    help="Model info in key=value format (can be specified multiple times)",
)
@click.pass_context
def add_model(ctx: click.Context, model_name: str, param: tuple[str, ...], info: tuple[str, ...]) -> None:
    """Add a new model to the proxy"""
    model_params: Final = _typed_params(param)
    upstream: Final = model_params.get("model")
    if not isinstance(upstream, str) or not upstream.strip():
        raise click.UsageError(
            f"--param model=<provider>/<model> is required, the upstream model {model_name} routes to, "
            f"like -p model=<provider>/{model_name}"
        )
    model_info: Final = dict(_key_value("--info", i) for i in info) if info else None

    client: Final = create_client(ctx)
    result: Final = client.models.new(
        model_name=model_name,
        model_params=model_params,
        model_info=model_info,
    )
    rich.print_json(data=result)


@models.command("update")
@click.argument("model-id")
@click.option(
    "--param",
    "-p",
    multiple=True,
    help=_PARAM_HELP,
)
@click.option(
    "--info",
    "-i",
    multiple=True,
    help="Model info in key=value format (can be specified multiple times)",
)
@click.pass_context
def update_model(ctx: click.Context, model_id: str, param: tuple[str, ...], info: tuple[str, ...]) -> None:
    """Update an existing model's configuration"""
    model_params: Final = _typed_params(param)
    model_info: Final = dict(_key_value("--info", i) for i in info) if info else None

    info_id: Final = (model_info or {}).get("id")
    if info_id is not None and info_id != model_id:
        raise click.UsageError(f"--info id={info_id} does not match MODEL_ID {model_id}")

    client: Final = create_client(ctx)
    result: Final = client.models.update(
        model_id=model_id,
        model_params=model_params,
        model_info=model_info,
    )
    rich.print_json(data=result)


def _filter_model(
    model: Mapping[str, object],
    model_regex: re.Pattern[str] | None,
    access_group_regex: re.Pattern[str] | None,
) -> str | None:
    model_name: Final = model.get("model_name")
    model_params: Final = model.get("litellm_params")
    model_info: Final = model.get("model_info", {})
    if not model_name or not model_params:
        return None
    model_id: Final = require_get(model_params).get("model")
    if not model_id or not isinstance(model_id, str):
        return None
    if model_regex and not model_regex.search(model_id):
        return None
    access_groups: Final = as_object_list(require_get(model_info).get("access_groups", []))
    if access_group_regex:
        if access_groups is None:
            return None
        if not any(isinstance(group, str) and access_group_regex.search(group) for group in access_groups):
            return None
    return model_id


def _print_models_table(added_models: list[ModelYamlInfo], table_title: str):
    if not added_models:
        return
    table: Final = rich.table.Table(title=table_title)
    table.add_column("Model Name", style="cyan")
    table.add_column("Upstream Model", style="green")
    table.add_column("Access Groups", style="magenta")
    for m in added_models:
        table.add_row(m.model_name, m.model_id, m.access_groups_str)
    rich.print(table)


def _print_summary_table(provider_counts: Mapping[str, int]):
    summary_table: Final = rich.table.Table(title="Model Import Summary")
    summary_table.add_column("Provider", style="cyan")
    summary_table.add_column("Count", style="green")

    for provider, count in provider_counts.items():
        summary_table.add_row(str(provider), str(count))

    total: Final = sum(provider_counts.values())
    summary_table.add_row("[bold]Total[/bold]", f"[bold]{total}[/bold]")

    rich.print(summary_table)


def get_model_list_from_yaml_file(yaml_file: str) -> list[dict[str, object]]:
    """Load and validate the model list from a YAML file."""
    with open(yaml_file, "r") as f:
        data: Final = _DECODED_YAML.validate_python(yaml.safe_load(f))
    if not data or not json_contains(data, "model_list"):
        raise click.ClickException("YAML file must contain a 'model_list' key with a list of models.")
    model_list: Final = subscript(data, "model_list")
    if not isinstance(model_list, list):
        raise click.ClickException("'model_list' must be a list of model definitions.")
    return model_list


def _model_list_from_yaml_argument(
    _ctx: click.Context, _param: click.Parameter, yaml_file: str
) -> Sequence[Mapping[str, object]]:
    return get_model_list_from_yaml_file(yaml_file)


def _get_filtered_model_list(
    model_list: Sequence[Mapping[str, object]],
    only_models_matching_regex: str | None,
    only_access_groups_matching_regex: str | None,
) -> tuple[tuple[Mapping[str, object], str], ...]:
    """Return (model, model_id) pairs for the models that pass the filter criteria."""
    model_regex: Final = re.compile(only_models_matching_regex) if only_models_matching_regex else None
    access_group_regex = re.compile(only_access_groups_matching_regex) if only_access_groups_matching_regex else None
    return tuple(
        (model, model_id)
        for model in model_list
        if (model_id := _filter_model(model, model_regex, access_group_regex)) is not None
    )


def _import_models_get_table_title(dry_run: bool) -> str:
    if dry_run:
        return "Models that would be imported if [yellow]--dry-run[/yellow] was not provided"
    else:
        return "Models Imported"


@models.command("import")
@click.argument(
    "model_list",
    metavar="YAML_FILE",
    type=click.Path(exists=True, dir_okay=False, readable=True),
    callback=_model_list_from_yaml_argument,
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be imported without making any changes.",
)
@click.option(
    "--only-models-matching-regex",
    default=None,
    help="Only import models where litellm_params.model matches the given regex.",
)
@click.option(
    "--only-access-groups-matching-regex",
    default=None,
    help="Only import models where at least one item in model_info.access_groups matches the given regex.",
)
@click.pass_context
def import_models(
    ctx: click.Context,
    model_list: Sequence[Mapping[str, object]],
    dry_run: bool,
    only_models_matching_regex: str | None,
    only_access_groups_matching_regex: str | None,
) -> None:
    """Import models from a YAML file and add them to the proxy."""
    provider_counts: Final[dict[str, int]] = defaultdict(int)
    added_models: Final[list[ModelYamlInfo]] = []
    sent_models: Final[list[ModelYamlInfo]] = []
    filtered_model_list: Final = _get_filtered_model_list(
        model_list, only_models_matching_regex, only_access_groups_matching_regex
    )

    if not dry_run:
        client: Final = create_client(ctx)

    for model, model_id in filtered_model_list:
        model_info_obj = _get_model_info_obj_from_yaml(model, model_id)
        if not dry_run:
            try:
                client.models.new(
                    model_name=model_info_obj.model_name,
                    model_params=model_info_obj.model_params,
                    model_info=model_info_obj.model_info,
                )
            except UnauthorizedError as error:
                if sent_models:
                    raise click.ClickException(
                        f"The proxy rejected the API key after {len(sent_models)} of {len(filtered_model_list)} "
                        "models were sent, so the import stopped there."
                    ) from error
                raise
            except Exception:
                pass  # For summary, ignore errors
            else:
                sent_models.append(model_info_obj)
        added_models.append(model_info_obj)
        provider_counts[model_info_obj.provider] += 1

    table_title: Final = _import_models_get_table_title(dry_run)
    _print_models_table(added_models, table_title)
    _print_summary_table(provider_counts)

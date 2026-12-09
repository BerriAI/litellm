import re
from pathlib import Path
from typing import Final

import click
import httpx

from litellm.agent_config import AgentConfig, EnumVariable, Label, Variable, get_agent_config

_IDENTIFIER: Final = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _value_type(variable: Variable) -> str:
    if isinstance(variable, EnumVariable):
        if not variable.values:
            raise ValueError("An enum variable must define at least one value")
        return f"Literal[{', '.join(map(repr, variable.values))}]"
    return variable.type


def _type_source(variable: Variable) -> str:
    value_type = _value_type(variable)
    return value_type if variable.required else f"NotRequired[{value_type}]"


def generate_prompt_module(config: AgentConfig) -> str:
    imports = ["from litellm.agent_config import AgentConfig"]
    definitions: list[str] = []
    has_enum = False
    for name, prompt in sorted(config.prompts.items()):
        if not _IDENTIFIER.fullmatch(name):
            raise ValueError(f"Invalid prompt name for code generation: {name!r}")
        if prompt.variables:
            types = ", ".join(f"{key!r}: {_type_source(value)}" for key, value in sorted(prompt.variables.items()))
            has_enum |= any(isinstance(variable, EnumVariable) for variable in prompt.variables.values())
            variables = f"_Variables_{name}"
            definitions.append(f"{variables} = TypedDict({variables!r}, {{{types}}})")
            signature = f"config: AgentConfig, /, **variables: Unpack[{variables}]"
            render = "**variables"
        else:
            signature = "config: AgentConfig, /"
            render = ""
        definitions.append(
            f"def render_{name}({signature}) -> str:\n    return config.prompt({name!r}).render({render})"
        )
    if any(prompt.variables for prompt in config.prompts.values()):
        optional = any(not value.required for prompt in config.prompts.values() for value in prompt.variables.values())
        imports.insert(0, f"from typing_extensions import {'NotRequired, ' if optional else ''}TypedDict, Unpack")
    if has_enum:
        imports.insert(0, "from typing import Literal")
    return "\n\n\n".join(["\n".join(imports), *definitions]) + "\n"


@click.group()
def prompts() -> None:
    """Generate typed render functions for named Lens prompts."""


@prompts.command()
@click.argument("agent")
@click.option("--label", type=click.Choice(["production", "staging"]), default="production", show_default=True)
@click.option("--version", type=click.IntRange(min=1))
@click.option(
    "--output", type=click.Path(dir_okay=False, path_type=Path), default=Path("agent_prompts.py"), show_default=True
)
def pull(agent: str, label: Label, version: int | None, output: Path) -> None:
    try:
        config = get_agent_config(agent, label, version)
        module = generate_prompt_module(config)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(module)
    except (OSError, ValueError, httpx.HTTPError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Wrote typed prompts for {agent} v{config.version} to {output}")

# /// script
# requires-python = ">=3.10"
# dependencies = ["PyYAML>=6.0.3,<7"]
# ///
"""Generate exact router aliases from a self-contained LiteLLM config.yaml."""

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile
from typing import Final

import yaml
from yaml.nodes import MappingNode, ScalarNode


def mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a YAML mapping with string keys")
    return value


def model_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.startswith(("os.environ/", "${")):
        raise ValueError(f"{field} must be a literal, nonempty model name. Render the config first.")
    return value


def insert_entries(source: str, node: MappingNode, entries: Mapping[str, object]) -> str:
    if node.flow_style:
        position: Final = node.end_mark.index - 1
        pairs: Final = json.dumps(entries, ensure_ascii=False)[1:-1]
        prefix: Final = source[:position]
        separator: Final = ", " if node.value and not prefix.rstrip().endswith(",") else ""
        return prefix + separator + pairs + source[position:]
    first: Final = node.value[0][0].start_mark
    indent: Final = " " * first.column
    newline: Final = "\r\n" if "\r\n" in source else "\n"
    lines: Final = yaml.safe_dump(dict(entries), sort_keys=False, allow_unicode=True).rstrip("\n").splitlines()
    return source[: first.index] + (newline + indent).join(lines) + newline + indent + source[first.index :]


def child_mapping(parent: MappingNode, name: str) -> MappingNode | None:
    for key, child in parent.value:
        if isinstance(key, ScalarNode) and key.value == name and isinstance(child, MappingNode):
            return child
    return None


def migrate(source: str) -> tuple[str, tuple[str, ...]]:
    config: Final = mapping(yaml.safe_load(source), "config")
    if config.get("include"):
        raise ValueError("Supply a single rendered config with includes resolved, so all deployments are considered.")
    rows: Final = config.get("model_list")
    if not isinstance(rows, list):
        raise ValueError("model_list must be a list")
    router: Final = mapping(config.get("router_settings", {}), "router_settings")
    aliases: Final = mapping(router.get("model_group_alias", {}), "router_settings.model_group_alias")
    groups: Final = router.get("routing_groups", [])
    if not isinstance(groups, list):
        raise ValueError("router_settings.routing_groups must be a list")
    reserved: Final = set(aliases) | {mapping(group, "routing group").get("group_name") for group in groups}
    global_aliases: Final = mapping(
        mapping(config.get("litellm_settings", {}), "litellm_settings").get("model_alias_map", {}),
        "litellm_settings.model_alias_map",
    )
    reserved.update(global_aliases)
    providers: Final = defaultdict[str, set[str]](set)
    targets: Final = defaultdict[str, set[str]](set)
    ineligible: Final = set[str]()
    notes: Final = list[str]()
    for index, row in enumerate(rows):
        deployment: Final = mapping(row, f"model_list[{index}]")
        public: Final = model_name(deployment.get("model_name"), f"model_list[{index}].model_name")
        params: Final = mapping(deployment.get("litellm_params"), f"model_list[{index}].litellm_params")
        provider: Final = model_name(params.get("model"), f"model_list[{index}].litellm_params.model")
        info: Final = mapping(deployment.get("model_info", {}), f"model_list[{index}].model_info")
        reserved.update((public, info.get("id"), info.get("team_public_model_name")))
        targets[provider].add(public)
        providers[public].add(provider)
        if "*" in provider or "*" in public or provider.startswith("auto_router/") or info.get("team_id"):
            ineligible.add(provider)

    additions: Final = dict[str, str]()
    for provider, names in sorted(targets.items()):
        if provider in aliases or names == {provider}:
            continue
        if len(names) != 1 or provider in reserved or provider in ineligible:
            notes.append(f"Skipped {provider!r} ({', '.join(sorted(names))})")
            continue
        target: Final = next(iter(names))
        if len(providers[target]) > 1:
            notes.append(f"Skipped {provider!r} because {target!r} routes to several provider names")
            continue
        if target in aliases or target in global_aliases:
            notes.append(f"Skipped {provider!r} because its target {target!r} is already an alias")
            continue
        additions[provider] = target
    if not additions:
        return source, tuple(notes)

    root: Final = yaml.compose(source, Loader=yaml.SafeLoader)
    if not isinstance(root, MappingNode):
        raise ValueError("Expected a YAML mapping")
    router_node: Final = child_mapping(root, "router_settings")
    alias_node: Final = child_mapping(router_node, "model_group_alias") if router_node else None
    merged_aliases: Final = {**aliases, **additions}
    new_router: Final = {**router, "model_group_alias": merged_aliases}
    node, entries = (
        (alias_node, additions)
        if alias_node is not None
        else (router_node, {"model_group_alias": merged_aliases})
        if router_node is not None
        else (root, {"router_settings": new_router})
    )
    updated: Final = insert_entries(source, node, entries)
    expected: Final = {**config, "router_settings": new_router}
    if yaml.safe_load(updated) != expected:
        raise ValueError(
            "The generated aliases would change another YAML value. Check shared anchors or duplicate keys."
        )
    return updated, tuple(notes)


def main() -> None:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path, help="Updated YAML file (may be the input file)")
    args: Final = parser.parse_args()
    try:
        source: Final = args.config.read_bytes().decode("utf-8")
        updated, notes = migrate(source)
        for note in notes:
            sys.stderr.write(f"{note}\n")
        output: Final = args.output.resolve()
        if output == args.config.resolve() and updated == source:
            return
        with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            path: Final = Path(temporary.name)
            try:
                temporary.write(updated.encode("utf-8"))
                temporary.close()
                if output.exists():
                    path.chmod(S_IMODE(output.stat().st_mode))
                os.replace(path, output)
            finally:
                path.unlink(missing_ok=True)
    except yaml.YAMLError as error:
        parser.exit(1, f"Invalid YAML ({type(error).__name__}). No output written.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

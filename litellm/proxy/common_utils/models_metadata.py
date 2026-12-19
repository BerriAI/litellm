"""The models-metadata oracle for the proxy's model listing.

A listing entry may carry ``describedby`` (OCI content descriptors). The descriptor's mediaType
says what it points at: an Arazzo profile or a facts document. This module validates that extension
against the models-metadata grammar and logs a warning per key outside it. It never raises: the
listing is served either way, because a vendor's native members belong to the vendor.
"""

from __future__ import annotations

from typing import Final, Iterable, Mapping, cast

from litellm._logging import verbose_logger
from litellm.proxy.common_utils.models_metadata_grammar import GRAMMAR_TABLE


class _Spec:
    __slots__ = ("types", "values", "nullable")

    def __init__(self) -> None:
        self.types: set[str] = set()
        self.values: list[str] = []
        self.nullable = False


def _parse(table: str) -> Mapping[str, _Spec]:
    paths: dict[str, _Spec] = {}
    for line in table.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = (line.split("\t") + ["", "", "", ""])[:4]
        entry = paths.setdefault(fields[0], _Spec())
        entry.types |= {name for name in fields[1].split("|") if name} or {"any"}
        entry.nullable = entry.nullable or "nullable" in fields[3]
        entry.values += [value for value in fields[2].split(",") if value]
    return paths


PATHS: Final[Mapping[str, _Spec]] = _parse(GRAMMAR_TABLE)


def _json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _walk(value: object, doc: str, grammar: str, warnings: list[dict[str, str]]) -> None:
    spec: Final[_Spec | None] = PATHS.get(grammar)
    if spec is not None:
        if value is None:
            if not spec.nullable:
                warnings.append({"path": doc or "(document)", "message": "null where a value is expected"})
            return
        got: Final[str] = _json_type(value)
        if "any" not in spec.types and got not in spec.types and not (got == "integer" and "number" in spec.types):
            warnings.append({"path": doc, "message": f"expected {' or '.join(sorted(spec.types))}, got {got}"})
            return
        if spec.values and not isinstance(value, (dict, list)) and str(value) not in spec.values:
            warnings.append({"path": doc, "message": f"value {value!r} is not one of {spec.values}"})

    if isinstance(value, list):
        for item in cast(list[object], value):
            _walk(item, doc, grammar, warnings)
        return
    if not isinstance(value, dict):
        return
    for key, child in cast(Mapping[str, object], value).items():
        if key.startswith("x-"):
            continue
        doc_child = f"{doc}.{key}" if doc else key
        grammar_child = f"{grammar}.{key}" if grammar else key
        if grammar_child in PATHS:
            _walk(child, doc_child, grammar_child, warnings)
        elif f"{grammar}.*" in PATHS:
            _walk(child, doc_child, f"{grammar}.*", warnings)
        else:
            warnings.append({"path": doc_child, "message": "unknown member (not in models-metadata v0)"})


def warnings_for(document: object) -> list[dict[str, str]]:
    """Warnings for one facts document."""
    warnings: list[dict[str, str]] = []
    _walk(document, "", "", warnings)
    return warnings


def warnings_for_describedby(extension: object) -> list[dict[str, str]]:
    """Warnings for the describedby extension of one listing entry."""
    warnings: list[dict[str, str]] = []
    _walk(extension, "describedby", "describedby", warnings)
    return warnings


def _describedby(entry: object) -> object:
    if isinstance(entry, Mapping):
        return cast(Mapping[str, object], entry).get("describedby")
    return getattr(entry, "describedby", None)


def check_listing(entries: Iterable[object]) -> int:
    """Log a warning per key outside the grammar in each entry's describedby extension.

    Returns the warning count, for callers that want it. Never raises: the listing is served
    either way.
    """
    count = 0
    for entry in entries:
        describedby = _describedby(entry)
        if describedby is None:
            continue
        try:
            warnings = warnings_for_describedby(describedby)
        except Exception as error:  # a document the walker cannot read is itself a warning
            verbose_logger.warning("models-metadata: describedby not checked: %s", error)
            continue
        for warning in warnings:
            verbose_logger.warning("models-metadata: describedby.%s: %s", warning["path"], warning["message"])
        count += len(warnings)
    return count

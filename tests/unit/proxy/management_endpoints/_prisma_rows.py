from collections.abc import Mapping, Sequence

Row = Mapping[str, object]


def _field_matches(value: object, condition: object) -> bool:
    match condition:
        case {"has": wanted}:
            return isinstance(value, Sequence) and wanted in value
        case {"in": Sequence() as allowed}:
            return value in allowed
        case {"not": excluded}:
            return value is not None and value != excluded
        case Mapping():
            raise AssertionError(f"filter {condition} is not modelled")
        case _:
            return value == condition


def _matches(row: Row, where: Mapping[str, object]) -> bool:
    return all(
        any(_matches(row, clause) for clause in condition)
        if field == "OR"
        else all(_matches(row, clause) for clause in condition)
        if field == "AND"
        else _field_matches(row[field], condition)
        for field, condition in where.items()
    )


def listed(rows: Mapping[str, Row], where: Mapping[str, object]) -> frozenset[str]:
    return frozenset(name for name, row in rows.items() if _matches(row, where))

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HookPlan:
    writer_stages: tuple[tuple[int, ...], ...] = ()
    validators: tuple[int, ...] = ()
    awaited: tuple[int, ...] = ()
    off_path: tuple[int, ...] = ()

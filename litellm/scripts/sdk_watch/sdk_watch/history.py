import itertools
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pydantic import BaseModel, ConfigDict

from sdk_watch.changelog import Release
from sdk_watch.graph import Handled, WatchState
from sdk_watch.implement import Implementation, Outcome
from sdk_watch.sources import Candidate, Sdk
from sdk_watch.triage import Finding, NeededChange


class CheckedRelease(BaseModel):
    model_config = ConfigDict(frozen=True)

    sdk: str
    version: str
    released: date


class CarriedFinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    sdk: str
    version: str
    released: date
    change: NeededChange


class RunHistory(BaseModel):
    model_config = ConfigDict(frozen=True)

    checked: tuple[CheckedRelease, ...] = ()
    carried: tuple[CarriedFinding, ...] = ()

    @property
    def checked_keys(self) -> frozenset[tuple[str, str]]:
        return frozenset((release.sdk, release.version) for release in self.checked)


def load_history(path: Path) -> RunHistory:
    return RunHistory.model_validate_json(path.read_bytes()) if path.exists() else RunHistory()


def save_history(path: Path, history: RunHistory) -> None:
    path.write_text(history.model_dump_json())


def carried_findings(history: RunHistory, sdks: tuple[Sdk, ...]) -> tuple[Finding, ...]:
    by_name: Final = MappingProxyType({sdk.name: sdk for sdk in sdks})
    return tuple(_finding(item, by_name[item.sdk]) for item in history.carried if item.sdk in by_name)


def next_history(previous: RunHistory, since: date, state: WatchState) -> RunHistory:
    still_in_window: Final = (release for release in previous.checked if release.released >= since)
    checked_now: Final = map(_checked, state.candidates)
    return RunHistory(
        checked=tuple(dict.fromkeys(itertools.chain(still_in_window, checked_now))),
        carried=tuple(
            map(
                _carried,
                itertools.chain(
                    state.deferred, _unfinished(state.implementations, since), _still_open(state.handled, since)
                ),
            )
        ),
    )


def _still_open(handled: tuple[Handled, ...], since: date) -> Iterator[Finding]:
    open_findings: Final = (item.finding for item in handled if item.match.open)
    return (finding for finding in open_findings if finding.candidate.release.released >= since)


def _unfinished(implementations: tuple[Implementation, ...], since: date) -> Iterator[Finding]:
    attempted: Final = (
        implementation.finding
        for implementation in implementations
        if implementation.report.outcome is not Outcome.NOT_NEEDED
    )
    return (finding for finding in attempted if finding.candidate.release.released >= since)


def _checked(candidate: Candidate) -> CheckedRelease:
    return CheckedRelease(
        sdk=candidate.sdk.name, version=candidate.release.version, released=candidate.release.released
    )


def _carried(finding: Finding) -> CarriedFinding:
    release: Final = finding.candidate.release
    return CarriedFinding(
        sdk=finding.candidate.sdk.name, version=release.version, released=release.released, change=finding.change
    )


def _finding(item: CarriedFinding, sdk: Sdk) -> Finding:
    release: Final = Release(version=item.version, released=item.released, entries=())
    return Finding(candidate=Candidate(sdk=sdk, release=release), change=item.change)

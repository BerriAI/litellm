import logging
import sys
import traceback
from collections.abc import Callable
from pathlib import Path

import pytest

from litellm.litellm_core_utils.traceback_formatting import format_exc_info, format_exception, format_stack_of


def _provider_failure(message: str) -> None:
    raise ValueError(message)


def _mapped_from_cause(message: str) -> None:
    try:
        _provider_failure(message)
    except ValueError as error:
        raise KeyError("mapped") from error


def _raised_while_handling(message: str) -> None:
    try:
        _mapped_from_cause(message)
    except KeyError:
        raise RuntimeError("first line\nsecond line")


def _context_suppressed(message: str) -> None:
    try:
        _raised_while_handling(message)
    except RuntimeError:
        raise TypeError("suppressed") from None


def _with_note(message: str) -> None:
    try:
        _provider_failure(message)
    except ValueError as error:
        if sys.version_info >= (3, 11):
            error.add_note("a note")
        raise


def _context_cycle(message: str) -> None:
    try:
        _provider_failure(message)
    except ValueError as first:
        try:
            raise KeyError("second")
        except KeyError as second:
            first.__context__ = second
            raise first


def _syntax_error_cause(message: str) -> None:
    try:
        compile("x = (", "generated.py", "exec")
    except SyntaxError as error:
        raise ValueError(message) from error


def _exception_group(message: str) -> None:
    try:
        _provider_failure(message)
    except ValueError as error:
        if sys.version_info >= (3, 11):
            raise ExceptionGroup("group", [error])  # noqa: F821  # builtin from Python 3.11, guarded by the version check
        raise


_RAISERS = (
    _provider_failure,
    _mapped_from_cause,
    _raised_while_handling,
    _context_suppressed,
    _with_note,
    _context_cycle,
    _syntax_error_cause,
    _exception_group,
)


def _name_of(raiser: Callable[..., None]) -> str:
    return raiser.__name__


def _raised(raiser: Callable[..., None], message: object) -> BaseException:
    try:
        raiser(message)
    except BaseException as error:
        return error
    raise AssertionError(f"{raiser.__name__} did not raise")


@pytest.mark.parametrize("raiser", _RAISERS, ids=_name_of)
def test_format_exception_matches_the_standard_formatter_on_first_and_repeated_stacks(
    raiser: Callable[..., None],
) -> None:
    first = _raised(raiser, "request 1")
    repeated = _raised(raiser, "request 2")

    assert format_exception(first) == "".join(traceback.format_exception(first))
    assert format_exception(repeated) == "".join(traceback.format_exception(repeated))


def test_format_exception_keeps_stacks_from_different_lines_apart() -> None:
    def fails_on_one_of_two_lines(second: bool) -> None:
        if second:
            raise ValueError("second line")
        raise ValueError("first line")

    first = _raised(fails_on_one_of_two_lines, False)
    second = _raised(fails_on_one_of_two_lines, True)

    assert format_exception(first) == "".join(traceback.format_exception(first))
    assert format_exception(second) == "".join(traceback.format_exception(second))


def test_format_stack_of_limits_to_the_first_frames() -> None:
    error = _raised(_raised_while_handling, "request")
    tb = error.__traceback__
    assert tb is not None
    frames = traceback.format_tb(tb)
    assert len(frames) > 1

    assert format_stack_of(tb) == "".join(frames)
    assert format_stack_of(tb, 1) == frames[0]


@pytest.mark.parametrize("raiser", _RAISERS, ids=_name_of)
def test_format_exc_info_matches_the_logging_formatter(raiser: Callable[..., None]) -> None:
    error = _raised(raiser, "request")
    exc_info = (type(error), error, error.__traceback__)

    assert format_exc_info(exc_info) == logging.Formatter().formatException(exc_info)


def test_format_exc_info_formats_the_traceback_it_is_given_when_it_is_not_the_exceptions_own() -> None:
    error = _raised(_mapped_from_cause, "request")
    other = _raised(_provider_failure, "other")
    exc_info = (type(error), error, other.__traceback__)

    assert format_exc_info(exc_info) == logging.Formatter().formatException(exc_info)
    assert format_exc_info((None, None, None)) == logging.Formatter().formatException((None, None, None))


def test_format_exception_keeps_identical_code_from_two_files_apart(tmp_path: Path) -> None:
    source = "def fails(message):\n    raise ValueError(message)\n"

    def loaded_from(name: str) -> Callable[..., None]:
        path = tmp_path / name
        path.write_text(source)
        namespace: dict[str, Callable[..., None]] = {}
        exec(compile(source, str(path), "exec"), namespace)
        return namespace["fails"]

    first = _raised(loaded_from("first_hook.py"), "request 1")
    second = _raised(loaded_from("second_hook.py"), "request 2")

    assert "first_hook.py" in format_exception(first)
    assert format_exception(second) == "".join(traceback.format_exception(second))


@pytest.mark.parametrize("tracebacklimit", [0, 1, -1])
def test_a_host_set_tracebacklimit_applies_to_stacks_formatted_before_it_was_set(
    monkeypatch: pytest.MonkeyPatch, tracebacklimit: int
) -> None:
    error = _raised(_raised_while_handling, "request")
    tb = error.__traceback__
    assert tb is not None
    format_exception(error)

    monkeypatch.setattr(sys, "tracebacklimit", tracebacklimit, raising=False)

    assert format_exception(error) == "".join(traceback.format_exception(error))
    assert format_stack_of(tb) == "".join(traceback.format_tb(tb))
    assert format_stack_of(tb, 1) == "".join(traceback.format_tb(tb)[:1])

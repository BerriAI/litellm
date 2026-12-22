from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter, ValidationError

_ERROR_CLASS: TypeAlias = Callable[..., Exception]
_GOOGLE_LOGIN_FAILURE: Final = TypeAdapter(tuple[str, str])


@functools.cache
def _google_login_failure_classes() -> Mapping[str, _ERROR_CLASS]:
    """The classes a Vertex AI login Rust could not complete may raise, by the name Rust gives."""
    from google.auth import exceptions as google_exceptions

    return MappingProxyType(
        {
            "ValueError": ValueError,
            "OSError": OSError,
            "google.auth.exceptions.DefaultCredentialsError": google_exceptions.DefaultCredentialsError,
            "google.auth.exceptions.MalformedError": google_exceptions.MalformedError,
            "google.auth.exceptions.InvalidValue": google_exceptions.InvalidValue,
            "google.auth.exceptions.InvalidResource": google_exceptions.InvalidResource,
            "google.auth.exceptions.RefreshError": google_exceptions.RefreshError,
            "google.auth.exceptions.TransportError": google_exceptions.TransportError,
            "google.auth.exceptions.OAuthError": google_exceptions.OAuthError,
        }
    )


def google_login_failure(error: Exception) -> Exception | None:
    """The exception Python's `VertexBase.load_auth` raises for a Vertex AI login Rust could not
    complete, from the class and text Rust names."""
    try:
        name, message = _GOOGLE_LOGIN_FAILURE.validate_python(getattr(error, "messages_google_login_failure", None))
    except ValidationError:
        return None
    login_failure: Final = _google_login_failure_classes().get(name)
    return None if login_failure is None else login_failure(message)

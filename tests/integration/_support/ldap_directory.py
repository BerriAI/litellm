"""A scripted LDAP directory over TLS: it accepts any bind and answers group and member searches from one mapping."""

import socketserver
import ssl
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from integration._support.tls import server_context, write_self_signed_cert
from ldap3.protocol.rfc4511 import (
    AttributeDescription,
    AttributeValue,
    BindResponse,
    LDAPDN,
    LDAPMessage,
    LDAPString,
    MessageID,
    PartialAttribute,
    PartialAttributeList,
    ProtocolOp,
    ResultCode,
    SearchResultDone,
    SearchResultEntry,
    Vals,
)
from ldap3.strategy.base import BaseStrategy
from pyasn1.codec.ber import decoder, encoder

GROUP_BASE: Final = "ou=groups,dc=example,dc=org"
PEOPLE_BASE: Final = "ou=people,dc=example,dc=org"
_Attributes = Mapping[str, Sequence[str]]


def _person_dn(user_id: str) -> str:
    return f"uid={user_id},{PEOPLE_BASE}"


@dataclass(slots=True)
class Directory:
    """``groups`` maps a group's cn to the uids it lists, and a test may replace it between two syncs."""

    groups: Mapping[str, Sequence[str]] = field(default_factory=dict)
    url: str = ""
    ca_cert: Path = Path()

    def _entries(self, base: str) -> tuple[tuple[str, _Attributes], ...]:
        if base == GROUP_BASE:
            return tuple(
                (f"cn={name},{GROUP_BASE}", {"cn": (name,), "member": tuple(map(_person_dn, user_ids))})
                for name, user_ids in self.groups.items()
            )
        if base.endswith(f",{PEOPLE_BASE}"):
            return ((base, {"uid": (base.split(",")[0].removeprefix("uid="),), "objectClass": ("inetOrgPerson",)}),)
        return ()

    def replies(self, request: bytes) -> tuple[bytes, ...]:
        message, _ = decoder.decode(request, asn1Spec=LDAPMessage())
        identity: Final = int(message["messageID"])
        operation: Final = message["protocolOp"]
        if operation.getName() == "bindRequest":
            return (_message(identity, "bindResponse", _succeeded(BindResponse)),)
        if operation.getName() != "searchRequest":
            return ()
        return (
            *(
                _message(identity, "searchResEntry", _entry(dn, attributes))
                for dn, attributes in self._entries(str(operation.getComponent()["baseObject"]))
            ),
            _message(identity, "searchResDone", _succeeded(SearchResultDone)),
        )


def _message(identity: int, name: str, operation: BindResponse | SearchResultEntry | SearchResultDone) -> bytes:
    message: Final = LDAPMessage()
    message["messageID"] = MessageID(identity)
    message["protocolOp"] = ProtocolOp().setComponentByName(name, operation)
    return encoder.encode(message)


def _succeeded(response: type[BindResponse | SearchResultDone]) -> BindResponse | SearchResultDone:
    result: Final = response()
    result["resultCode"] = ResultCode("success")
    result["matchedDN"] = LDAPDN("")
    result["diagnosticMessage"] = LDAPString("")
    return result


def _entry(dn: str, attributes: _Attributes) -> SearchResultEntry:
    listed: Final = PartialAttributeList()
    for position, (name, values) in enumerate((name, values) for name, values in attributes.items() if values):
        stored = Vals()
        for index, value in enumerate(values):
            stored[index] = AttributeValue(value)
        attribute = PartialAttribute()
        attribute["type"] = AttributeDescription(name)
        attribute["vals"] = stored
        listed[position] = attribute
    entry: Final = SearchResultEntry()
    entry["object"] = LDAPDN(dn)
    entry["attributes"] = listed
    return entry


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, directory: Directory, context: ssl.SSLContext) -> None:
        self.directory: Final = directory
        self.context: Final = context
        super().__init__(("127.0.0.1", 0), _Session)


class _Session(socketserver.BaseRequestHandler):
    server: _Server

    def handle(self) -> None:
        with self.server.context.wrap_socket(self.request, server_side=True) as connection:
            pending = b""
            while received := connection.recv(65536):
                pending += received
                while 0 < (size := BaseStrategy.compute_ldap_message_size(pending)) <= len(pending):
                    for reply in self.server.directory.replies(pending[:size]):
                        connection.sendall(reply)
                    pending = pending[size:]


@contextmanager
def ldap_directory(path: Path) -> Iterator[Directory]:
    certificate, key = write_self_signed_cert(path)
    directory: Final = Directory(ca_cert=certificate)
    with _Server(directory, server_context(certificate, key)) as server:
        directory.url = f"ldaps://localhost:{server.server_address[1]}"
        thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield directory
        finally:
            server.shutdown()
            thread.join()

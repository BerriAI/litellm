Request shapes of the public SCIM documentation: RFC 7644 section 3.5.2 (PATCH), the Okta SCIM
2.0 provisioning documentation and the Microsoft Entra provisioning documentation. Member ids and
e-mail addresses are replaced by values this gateway accepts (ULID user ids, e-mail user names);
operation names, paths and payload structure are unchanged.

`okta_sample` and `entra_sample` are request sequences written from the same public documentation
for the replay driver in `support/scim_replay.rs` (one JSON file per exchange, replayed in file
name order). `okta_recorded` and `entra_recorded` are the place for real captures of a tenant
talking to a gateway; they are replayed in addition when present. A capture is redacted before it
is checked in: e-mail domains become `example.com` (Okta) or `testuser.com` (Entra), names, ids and
tokens are replaced, and no `Authorization` header is kept.

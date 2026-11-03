# ADR 009: SAML 2.0 library is `samael` with the `xmlsec` feature, wrapped by gateway-owned defenses

Status: Superseded by ADR 023

## Context

Design §8.21.4 (SAML 2.0 bullet "library choice") and §15 (risk row "SAML depends on C libraries such as libxml2, xmlsec1, and OpenSSL"). Phase P0-R task R5. The decision is consumed by the SAML work in phase P6 (`infra-identity`). No code implements it yet

The design picked `samael` with its `xmlsec` feature and asked Phase 0 to check that the crate is still maintained, with a thin FFI wrapper over xmlsec1 as the fallback. A pure-Rust XML-DSig stack is out of scope: the design already judged that writing exclusive canonicalization (exc-c14n) ourselves is riskier than linking the C libraries

All facts below were retrieved on 2026-11-01. Where a fact is the author's reading of source rather than a published statement, it says so

### Evaluation facts

| Item | Finding | Source |
|---|---|---|
| Latest version and date | `samael` 0.0.22, published 2026-07-07; license MIT; not yanked | crates.io API `https://crates.io/api/v1/crates/samael` (2026-11-01) |
| Release cadence | 22 releases since 2021-08. Last four: 0.0.19 (2025-05-04), 0.0.20 (2026-03-20), 0.0.21 (2026-06-17), 0.0.22 (2026-07-07). A 10-month gap in 2025, then three releases in four months | same, `versions[].created_at` |
| Pre-1.0 | Version is `0.0.x`; the README says "This is a work in progress". No semver stability promise | `https://github.com/njaremko/samael/blob/master/README.md` (2026-11-01) |
| Adoption | 840,092 total downloads; 8 reverse dependencies on crates.io | `https://crates.io/api/v1/crates/samael`, `.../reverse_dependencies` (2026-11-01) |
| Maintainer activity | Last push 2026-07-17 (merge of PR #98 "Replace panic with an error"). 18 open issues and PRs; 109 stars. Main author `njaremko` (75 contributions), then `Weasy666` (8), `jmpesp` (5). Effectively a one-maintainer project with occasional contributors. No commit in the 3.5 months before retrieval | `https://api.github.com/repos/njaremko/samael` and `/commits`, `/contributors` (2026-11-01) |
| Security advisories | The GitHub security-advisories list for the repo is empty. No `crates/samael` entry in the RustSec advisory database (HTTP 404 on `https://api.github.com/repos/rustsec/advisory-db/contents/crates/samael`). Absence of an advisory is not proof of safety for a library with this review history | `https://api.github.com/repos/njaremko/samael/security-advisories`; RustSec URL above (2026-11-01) |
| Security-relevant history | 0.0.22 changelog commit "security: update `quick-xml` to version 0.41.0" (2026-07-03, issue #96). Issue #4 "SAML response signature verification" closed in 2020. PR #98 removed a `panic` on a parse path (2026-07-10) | `https://github.com/njaremko/samael/commits/master`, issues #4, #96, PR #98 |
| Open issues that matter | #82 (opened 2026-03-12): signature verification fails against xmlsec 1.2.3x because child ID nodes are not registered with `xmlSecAddIDs`; works on 1.2.2x. This is a build-environment compatibility bug on the exact feature we need. #99 (2026-07-24): `xmlsec` feature does not compile on Windows MSVC (not our target). #90: AES-192/256 assertion decryption is not implemented | `https://github.com/njaremko/samael/issues/82`, `/99`, `/pull/90` |
| C libraries and features | Default feature set is `["xmlsec"]`; `xmlsec = [libc, lazy_static, libxml]`. The README lists the system libraries needed for the `xmlsec` feature: libiconv, libtool, libxml2, libxslt, libclang, openssl, pkg-config, xmlsec1. Build deps include `bindgen ^0.72` and `pkg-config`; `openssl` / `openssl-sys` are required even without the feature (used for certificates and assertion decryption); `libxml` is pinned `=0.3.3`. XML parsing outside XML-DSig uses `quick-xml ^0.41` (pure Rust). Without the feature the crate compiles `crypto_disabled.rs` and cannot verify signatures | crates.io API `.../samael/0.0.22` and `.../0.0.22/dependencies`; README; `src/crypto/` file list on GitHub; 0.0.22 source from `https://crates.io/api/v1/crates/samael/0.0.22/download` (all 2026-11-01) |
| Response and assertion signature | `parse_xml_response` calls `reduce_xml_to_signed_with_allowed_algorithms`, which verifies each `ds:Signature` with xmlsec1 and then prunes every node not covered by a verified Reference (`prune_unverified_nodes`); the unsigned-wrapper case has a test `test_default_response_api_ignores_unsigned_response_wrapper_for_signed_assertions`. Duplicate ID attributes are rejected (`collect_id_attributes_rejects_duplicate_values`). Multiple, nested, or unexpected elements inside the verified Response shell are rejected (`reject_multiple_assertions`, `reject_nested_assertion`, `reject_unexpected_element`). This is the node-identity reduction §8.21.4 asks for, but it is source-reading evidence, not a published guarantee | 0.0.22 source `src/crypto/xmlsec/mod.rs`, `src/service_provider/mod.rs`, `src/service_provider/tests.rs` (2026-11-01) |
| Encrypted assertions | Supported for key transport `rsa-oaep-mgf1p` and `rsa-1_5`, and for content encryption `aes128-cbc` and `aes128-gcm` only. AES-192/256 is an open PR (#90). `rsa-1_5` is a known padding-oracle class and must not be accepted | README; PR #90 |
| Algorithm allow-listing | Present since 0.0.21/0.0.22: `ServiceProvider.allowed_signature_algorithms: Option<Vec<AllowedSignatureAlgorithm>>` (RSA-SHA256/384/512, ECDSA-SHA256/384/512, DSA-SHA256); checks the SignatureMethod and every Reference DigestMethod. **The default is `None`, which allows all algorithms** (doc comment: "By default, all algorithms are allowed"). It is opt-in and has no deny-by-default for SHA-1, HMAC, or MD5. PRs #89 and #94 added it | 0.0.22 `src/crypto/mod.rs`; PRs #89, #94 |
| Time and binding checks | `max_issue_delay` default 90 s, `max_clock_skew` default 180 s (both configurable; design wants 60 s). Checks exist for audience restriction, `SubjectConfirmationData` `Recipient` against ACS URL, `InResponseTo` (response and assertion, against caller-supplied possible request IDs), `NotBefore` / `NotOnOrAfter`, and Destination. No replay cache and no request-ID store: the caller supplies the IDs | 0.0.22 `src/service_provider/mod.rs` lines 184-210, 474-700 |
| DTD / XXE | A grep of 0.0.22 `src` for `DTD`, `ENTITY`, `XXE` finds no handling. The XML-DSig path parses with libxml2 through the `libxml` crate; whether DTD loading and entity substitution are disabled there is **not verified** | grep of the 0.0.22 download (2026-11-01) |

### Fallback: thin FFI over xmlsec1 (estimate, not a public fact)

Scope: a new `*-sys` or in-tree binding for libxml2 plus xmlsec1 (parse, register IDs, `xmlSecDSigCtxVerify`, key manager with pinned certificates, `xmlSecEncCtx` decrypt), a safe wrapper, the reduction-to-verified-nodes logic, SP metadata, and AuthnRequest signing. samael's own xmlsec layer is a modified copy of `rust-xmlsec` (README), which shows the size of the task. Estimate: 4 to 6 engineer-weeks for the verify and decrypt path with tests, plus about 1 week per year of upkeep against xmlsec1 and libxml2 API changes (issue #82 is an example). Risk: we own a memory-unsafe FFI surface and the node-selection logic, which is the exact place where signature-wrapping bugs live. The C-library CVE exposure is identical to the `samael` route; only the Rust glue differs

## Decision

**[设计方决定]** Use `samael` with the `xmlsec` feature as the SAML library, pinned to an exact version (`=0.0.22` at the time of writing) in the workspace `Cargo.toml`, with `default-features = false, features = ["xmlsec"]` stated explicitly. Keep the thin xmlsec1 FFI wrapper as a documented fallback, not as a parallel implementation

Reasons, from the table: the crate is current (0.0.22, 2026-07-07, three releases in 2026), its verification path already prunes to nodes covered by a verified Reference and rejects duplicate IDs and multi-Assertion shells (which is what §8.21.4 requires), it has algorithm allow-listing, and it uses the same C libraries the design already accepted. Writing our own binding would cost weeks and move the wrapping-attack risk into code we alone review

This choice is accepted only on the terms below, because the evidence also shows weak points: a single active maintainer, `0.0.x` versioning, an allow-list that is off by default, 180 s default skew, AES-128-only decryption, no replay cache, and open issue #82 against xmlsec1 1.2.3x

1. **Gateway-owned wrapper.** `infra-identity` exposes a gateway-defined `SamlVerifier` and never lets `samael` types or defaults reach `app` or `domain`. Every default that differs from the design is set explicitly: `allowed_signature_algorithms = Some(...)` from the table below, `max_clock_skew = 60 s`, `max_issue_delay` per configuration
2. **Pin and vendor.** The exact version is pinned and the source is vendored (`cargo vendor`) so a security fix can be patched locally without waiting for upstream. The xmlsec1 and libxml2 versions are pinned in the build image and checked in P6 CI against issue #82
3. **Fallback trigger.** Switch to the xmlsec1 FFI wrapper (a new ADR superseding this one) if any of the following holds: a signature-wrapping or verification-bypass bug is reported in `samael` and not fixed upstream within 30 days; there is no release or maintainer activity for 12 months while a relevant libxml2 / xmlsec1 / OpenSSL advisory is open; or the P6 attack suite below cannot be made to pass with wrapper-level changes only
4. **Re-evaluate at P6 start.** Re-run this evaluation (version, advisories, issue #82, DTD handling) when P6 begins and record the result in the P6 plan

## Alternatives Considered

**Thin FFI over xmlsec1 and libxml2 (own binding).** Same C libraries and CVE exposure, 4 to 6 engineer-weeks (estimate above), and we own node selection and unsafe code. Rejected for now, kept as the fallback because it removes the dependence on one maintainer

**Pure-Rust XML-DSig.** Rejected by the design: no mature, reviewed exc-c14n and XML-DSig implementation was identified, and the 2017-era SAML bugs (CVE-2017-11427 class) came from canonicalization and DOM handling, which we would have to rebuild. This ADR did not survey pure-Rust crates again, so the claim rests on the design's earlier judgment

**Use `samael` without a wrapper and trust its defaults.** Rejected: the allow-list is opt-in, the default skew is 180 s, and no replay cache exists

## Consequences

Benefits:

- Verification, encryption, metadata, and the time and binding checks come from existing code, so P6 effort goes to defenses and tests rather than FFI
- The pruning-to-verified-nodes design matches the §8.21.4 rule "use only the Assertion node covered by a verified Reference"
- The fallback is bounded: the wrapper boundary means swapping the engine does not change `app`

Costs and risks:

- A single-maintainer `0.0.x` dependency in the authentication path. Mitigation: pin, vendor, trigger rules above
- The build and runtime images need libxml2, xmlsec1, OpenSSL, libxslt and libtool dev packages, and the runtime image either links them statically or ships them (distroless-cc plus these libraries). All of them go into CVE monitoring, libxml2 first
- Only AES-128 assertion decryption works until upstream PR #90 lands or we carry the patch. IdPs that choose AES-256 will fail; the provider setup page must tell administrators to configure AES-128 or we carry the patch in the vendored copy
- DTD and entity handling of the XML-DSig parse path is unverified; P6 must prove it with a test and add a pre-parse guard

### Extra defenses P6 must implement and test regardless of the library choice

Each item has a failing-first test using recorded or published real SAML samples and attack variants (no mock signatures); the whole set is the attack suite named in design §15's test row ("XSW, unsigned Assertion, comment injection, XXE, SHA-1, KeyInfo-supplied certificate, replay")

1. **Pre-parse guard (before any XML library sees the bytes).** Reject decoded payloads over 256 KiB; reject any `<!DOCTYPE` or `<!ENTITY`; limit element depth and attribute count. Test: billion-laughs and external-entity payloads are rejected before parsing, and also rejected by the parser if the guard is bypassed in the test
2. **Signature-wrapping (XSW) attack tests.** At minimum the eight classic XSW variants (signed Response with a moved or duplicated Assertion; signed Assertion cloned into `Extensions`, `Object`, or `Subject`; unsigned Assertion wrapped around a signed one), plus: duplicate `ID` values, multiple Assertions, Assertion outside the signed Response, signature over an element other than the one consumed. Assertion: the identity returned is read only from the node whose identity matches the verified Reference, and every variant is rejected
3. **Disabled algorithm table (deny by default).** Allowed: RSA-SHA256/384/512 and ECDSA-SHA256/384/512 for SignatureMethod, SHA-256/384/512 for DigestMethod, exc-c14n canonicalization. Rejected: any SHA-1 signature or digest, MD5, HMAC-based SignatureMethod, DSA, RSA key sizes below 2048 bits, and `rsa-1_5` key transport for encrypted assertions (keep only OAEP). The rejected set is fixed in code and cannot be re-enabled by configuration; in particular SHA-1 is rejected unconditionally. Configuration can only narrow the allow-list, and the wrapper rejects an empty allow-list instead of falling back to "all". Test each rejected URI, and test that `samael`'s own `None` default is never reachable
4. **Pinned certificates only.** Verify with the IdP certificates from the stored IdP metadata; ignore `KeyInfo` certificates inside the message. Test: a message signed by an attacker key that embeds its own certificate is rejected
5. **Clock bounds.** `max_clock_skew` is 60 s (design §8.21.4), and `max_issue_delay` has an explicit bound; `NotBefore` / `NotOnOrAfter` on Conditions and SubjectConfirmationData are both checked. Tests at skew-1, skew, skew+1 seconds for both ends
6. **Audience, Recipient, Destination, InResponseTo.** Audience equals the SP entityID; `Recipient` equals this provider's ACS URL; `Destination` equals the ACS URL; for SP-initiated flows `InResponseTo` equals a request ID stored in Redis (`saml_req:{id}`) and is consumed with GETDEL; IdP-initiated is off by default. Test: wrong value in each field, missing field, response for a request issued to another provider
7. **Replay cache.** For every SAML flow (SP-initiated and IdP-initiated), store the Assertion ID in Redis (`saml_replay:{assertion_id}`) until `NotOnOrAfter` plus the allowed clock skew, with SET NX; a second use is rejected. Test: same signed response posted twice, across two gateway instances. The replay check fails closed when Redis is unavailable
8. **Assertion structure.** Require `WantAssertionsSigned=true` by default; reject encrypted assertions when no decryption key is configured; reject responses with a non-success `StatusCode`
9. **Canonical text for identity fields.** NameID and attribute values are read from canonicalized text nodes only; comment-injection payloads (the CVE-2017-11427 class) must yield the full string or be rejected, never a truncated one
10. **Library-version gate.** A P6 test builds with the pinned xmlsec1 and libxml2 and runs the whole suite, so a library upgrade that reproduces issue #82 fails CI instead of failing logins; `cargo audit` and an image-level scan cover the C libraries

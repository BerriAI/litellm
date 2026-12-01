# Replay fixtures and the recording batch procedure

This directory holds the recordings that offline replay serves (adr_010, design section 11). Every sample is a real exchange between our gateway and a real provider, made with credentials the user supplies. Nothing here is synthesized, copied from another project, or taken from customer data.

## Layout

```
replay/<provider>/<family>/<mode>/<sample_id>/
    request.json          client request
    exchange-<n>.json     outbound request and upstream response metadata, one per attempt
    exchange-<n>.frames   response frames with their relative arrival offsets
    expect.toml           approved expectation (adr_010 oracle O1)
replay/<provider>/batches/<batch_id>/manifest.toml
```

`family` is one of the Call-shape families of adr_010 section 2 and `mode` is `non_stream` or `stream`. A sample is at most 8 MiB. Which cells must exist, and how many samples each needs, is `tests/test_suite/suite/e2e/record_plan.rs`. Its check `e2e::record_plan::cells_cover_minimums` derives the required cells from the 15 sample provider rows of appendix A.1 and fails on any cell the plan lacks.

## Preconditions

A batch needs three things from the user, none of which this repository can supply.

1. A dedicated credential or provider project for one provider. No other traffic may use it during the window.
2. A list-price, pay-as-you-go account. If only a discounted account exists, the reviewer writes the discount factor into `manifest.toml`.
3. A reviewer who is not the recorder. The reviewer signs `expect.toml` and the manifest.

The environment variables per provider are in the credential table of the P3 plan (Task 0 table). Credentials go through `SecretValue` only and never appear in logs, recordings, or the manifest. The manifest holds a credential label, never the secret.

## Procedure for one batch

One batch is one provider, one credential, and one closed window `[t0, t1]`.

1. Quiet period before the window. Make sure nothing else uses the credential for at least 10 minutes before `t0`, so the provider export can be cut cleanly.
2. Window. Set `t0` (UTC) and record `git rev-parse HEAD` as the gateway tip SHA. Run the live cases of that provider in record mode, with the recording hook enabled through `[http.record] dir` in the bootstrap config:

   ```
   LITELLM_TEST_MODE=record LITELLM_TEST_NETWORK=1 \
     cargo test --profile release-fast --test test_suite e2e::recorded::<provider>
   ```

   The record plan drives each cell to its minimum (10 successes per cell for a sample provider, one request per required error class, and stream truncations derived from the stream recordings without new upstream calls). Request content is authored by the project for testing and holds no personal data. Set `t1` when the last case ends.
3. Quiet period after the window. Another 10 minutes with no traffic on the credential.
4. Import. For each family and mode in the batch:

   ```
   cargo run --profile release-fast -p xtask -- replay-import \
     --batch <raw batch dir> --provider <p> --family <f> --mode <m>
   ```

   Import writes the layout above, replaces account, organization and project ids with fixed placeholders frame by frame, never overwrites an existing file, and writes a `manifest.toml` skeleton. An id split across frames fails the import. Authorization headers, cookies and keys in URLs were already replaced by the recording hook at capture time.
5. Expectations. The first replay produces `expect.toml`. The reviewer checks it field by field against the raw upstream response and the design rules (section 6.4 mapping rows, 6.5 error table, 8.7.1 and 8.18.3 settlement bases, the provider's official API reference). It stores the raw upstream usage totals beside the normalized meters, and the cost as explicit lines `(meter, quantity, catalog field key, unit price, multiplier)` from the pinned catalog snapshot. Redaction never touches a compared field.
6. Secret scan. `cargo run --profile release-fast -p xtask -- replay-scan` must exit 0. Any hit fails the batch, and findings print only the path, offset and rule name, never the bytes.
7. Commit as `test(fixtures): record <provider> batch <id>`.

## manifest.toml

The skeleton written by `replay-import` has these fields.

| Field | Meaning |
|---|---|
| `batch_id` | The batch directory name |
| `provider` | Provider id as in appendix A.1 |
| `samples` | Sample ids in the batch |
| `window_start`, `window_end` | `t0` and `t1`, UTC |
| `gateway_tip_sha` | Gateway commit that made the recording |
| `price_version` | Pinned catalog `price_version` the expectations were priced with |
| `credential_label` | A label for the credential or project, never the secret |
| `recorder`, `reviewer` | Two different people |
| `[reconciliation] status` | `pending` until the O2 record below is filled in |

The reviewer also adds, where they apply, the discount factor `d` (1 for list price), the waiver records of adr_010 section 7 (id, sample ids, fields, observed and expected values, root cause with evidence, anchor, proposer, approver, `expect.toml` hash), and the reconciliation figures of the next section. A waiver dies when its sample is re-recorded.

## O2 export placement and reconciliation

The provider's own usage export, and the cost export where one exists, for `[t0, t1]` is the second oracle. It is read no earlier than 72 hours after `t1`.

1. Export usage (and cost) for the credential or project over the window, with the same quantum the provider reports.
2. Place the raw export files in `replay/<provider>/batches/<batch_id>/o2/`. They hold no secrets, and `replay-scan` covers them.
3. Fill `[reconciliation]` in the manifest. Per meter, record the summed gateway usage, the export total, the export's rounding granularity `g`, and the number of export rows `n_lines`. Compare against adr_010 section 5: `|sum u_gw - U_prov| <= g * n_lines` for upstream-reported meters (samples with `PartialEvidence` or `usage_source = estimated` are excluded), and within 5 percent for estimated meters.
4. Cost is reconciled only for USD accounts with a cost export and a billed amount of at least USD 5.00, using `|d * sum c_gw - C_bill| <= n_lines * q / 2 + 0.001 * C_bill`. Otherwise the reviewer records, per priced field the batch used, the provider's public price page and the date checked, and sets `status` to the matching not-reconcilable reason.
5. The reviewer sets `status` to `reconciled` or `not_reconcilable` and signs the manifest. Commit as `test(fixtures): reconcile <provider> batch <id>`.

## Review and sign-off

A batch passes when every sample's `expect.toml` is reviewed by someone other than the recorder, `replay-scan` is clean, and the reconciliation record meets section 5 or is marked not reconcilable with the reviewer's price evidence. An intended change to an outbound request is accepted only by re-recording the sample, which reopens its review and voids its waivers. At cut-over every cell must have been recorded within the previous 90 days.

## Cells that do not apply

A count_tokens (`ct`) cell is recorded only for providers with a native, free countTokens path (design 7.3.8, plan D33): anthropic, bedrock, vertex_ai, and azure_ai (Claude on Foundry, whose matrix row cites the Anthropic token counting documentation). Every other sample provider answers `ct` by local estimation, so there is no upstream exchange to record and the cell is not applicable. This covers gemini, whose countTokens endpoint exists but is documented without a statement on cost, so the adapter does not use it natively. The record plan therefore has 73 cells and the N_min floor is 1044 (the earlier 74 and 1057 counted gemini ct). `cells_cover_minimums` derives the same set and fails if the plan holds a cell outside it.

## Status

No batch has been recorded. Provider credentials and the reviewer are not yet available, so steps 2 to 7 and the 72-hour reconciliation are open items. They are listed in `docs/superpowers/live-acceptance-register.md` (G16, G17, and the P3 Task 33 row).

## Gateway configuration for replay

Replay starts the gateway in front of the recorded upstream with the deployments of `gateway.toml` (design section 11, adr_036). The shared file is `replay/gateway.toml`; a `gateway.toml` next to a sample replaces the group of the same name. Unknown keys are refused. A credential field may only hold `replay-placeholder`; any other value is refused and a deployment with a credential is not replayed.

```
[[group]]
name = "<model of request.json>"
provider = "<provider id of the deployment row>"

[[group.deployment]]
label = "<deployment id of the recording>"   # expect.toml attempts name deployments by it
model = "<upstream model>"
base_path = "/v1"                            # path prefix after the recorded upstream URL
```

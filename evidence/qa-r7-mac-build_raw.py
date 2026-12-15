"""Builds the round 7 raw output markdown for head 3715f97a819, which ran on the Mac after the VM login expired.
usage: build_raw_mac.py <mac dir> <out.md>"""
import os, re, sys

M, OUT = sys.argv[1], sys.argv[2]
RAW = f"{M}/raw"
HEAD, BASE = "3715f97a819baf1e239e9a70c175e8980645a1de", "02108437a48"
# (title, [(label, leg note, drivers)])
GROUPS = (
    ("`no_log_mode: redact`, spend logs ledger at its default (on), ScaleDown and Mistral OCR through the scripted upstream, Gemini-format requests, admin custom callback",
     [("bm-redact-extra", f"Before, merge base {BASE}", ("fg_cases", "extra_cases", "tc_cases", "cb_cases", "cases", "cases2", "burst_r1", "burst_r2")),
      ("hm-redact-extra", f"After, {HEAD[:11]}", ("fg_cases", "extra_cases", "tc_cases", "cb_cases", "cases", "cases2", "burst_r1", "burst_r2"))]),
    ("The same with `general_settings.use_spend_logs_ledger: false`",
     [("bm-redact-extranl", f"Before, merge base {BASE}", ("fg_cases", "tc_cases", "cb_cases", "cases", "cases2")),
      ("hm-redact-extranl", f"After, {HEAD[:11]}", ("fg_cases", "tc_cases", "cb_cases", "cases", "cases2"))]),
    ("`no_log_mode: redact` and `log_raw_request_response: true`, head only",
     [("hm-redact-raw", f"After, {HEAD[:11]}", ("tc_cases", "cb_cases", "stream_reps", "post_raw"))]),
    ("`no_log_mode` unset, head only", [("hm-unset-main", f"After, {HEAD[:11]}", ("tc_cases", "cb_cases", "cases", "cases2", "stream_reps"))]),
    ("`no_log_mode: redact`, admin CustomLoggerV2 with `honors_no_log`, head only", [("hm-redact-v2", f"After, {HEAD[:11]}", ("v2_cases",))]),
    ("`no_log_mode` unset, admin CustomLoggerV2 with `honors_no_log`, head only", [("hm-unset-v2", f"After, {HEAD[:11]}", ("v2_cases",))]),
)


HOME = os.path.expanduser("~")


def mask(text):
    text = text.replace("<redacted>", "sk-<rig master key>").replace(f"{HOME}/rigs/lit11195/qa/r7/mac/", "<rig>/")
    text = text.replace(f"{HOME}/wt/", "<worktrees>/").replace(f"{HOME}/venvs/", "<venvs>/").replace(f"{HOME}/", "~/")
    return re.sub(r"sk-[A-Za-z0-9_\-]{16,}", "sk-<rig virtual key>", text)


def read(path):
    return mask(open(path).read()) if os.path.exists(path) else None


def command_line(label, drv):
    log = "".join(read(f"{RAW}/{label}-{name}") or "" for name in ("run.log", "run2.log", "run-burst.log"))
    m = re.search(rf"^\$ .*q-{drv}\.py.*$", log, re.M)
    return m.group(0) if m else None


def section(label, drv):
    txt = read(f"{RAW}/{label}-{drv}.out")
    if txt is None:
        return None
    cmd = command_line(label, drv) if drv != "post_raw" else f"$ python -I <rig>/q-post_raw.py <port> {label} <rig>/q-{label}/post_raw.json"
    return f"#### {drv}\n\n```text\n{(cmd + chr(10)) if cmd else ''}{txt.strip()}\n```\n"


parts = [f"# /qa round 7 raw output for {HEAD[:11]}, PR 58679\n",
         f"Before is the merge base {BASE}, After is {HEAD}. RAN ON MAC: VM login expired. Every proxy ran on the Mac with "
         "`--num_workers 2` and `TIMEOUT_WORKER_HEALTHCHECK` unset, its own Postgres database (a Postgres 16 container), its own Redis cache, "
         "a `generic_api` sink, OTel to a Jaeger container, Prometheus, and the admin's own Python callback, importing litellm from the leg's "
         "worktree with one shared Mac venv that holds the Rust extension built from the same Rust sources as both trees. Real OpenAI and "
         "Gemini calls. gpt-mini is openai/gpt-5.4-mini, gem-flash is gemini/gemini-2.5-flash-lite, and gem-badkey-nolog, gem-badkey-plain, "
         "and gem-badkey-header are the same Gemini model with an invalid API key (one deployment per twin, so a cooled-down deployment never "
         "answers for the next twin), which Google rejects with a 401. The ScaleDown and Mistral OCR models talk to the scripted upstream "
         "(fake_upstream.py), since no ScaleDown or Mistral key was available, and it answers an OCR document holding FAIL400 with a 400. "
         "The base and head pairs ran at the same time, with the spend logs ledger at its default and with `use_spend_logs_ledger: false`. "
         "The raw logging, unset, and v2 variants ran at this head only and are compared with the previous head 65202f51490, whose base "
         "comparison ran on the VM. Mac burst timings are not comparable to VM timings. Rig virtual keys and the rig master key are masked. "
         "Each driver section starts with the command line the runner printed from the string it ran.\n",
         "## Boot logs\n"]
for name, title in (("legboot-head-mac.out", f"After, {HEAD[:11]}, ledger on and off"), ("legboot-base-mac.out", f"Before, {BASE}, ledger on and off"),
                    ("legboot-head-more-mac.out", f"After, {HEAD[:11]}, raw logging, unset, and v2 variants")):
    txt = read(f"{RAW}/{name}")
    if txt:
        parts.append(f"### {title}\n\n```text\n{txt.strip()}\n```\n")
txt = read(f"{RAW}/legboot-head-startup-mac.out")
if txt:
    parts.append(f"## Startup with a mistyped `no_log_mode` at {HEAD[:11]}\n\n```text\n{txt.strip()}\n```\n")
for title, labels in GROUPS:
    parts.append(f"## {title}\n")
    for label, note, drivers in labels:
        if not os.path.exists(f"{RAW}/{label}-config.yaml"):
            continue
        parts.append(f"### {note} ({label})\n\n```yaml\n{(read(f'{RAW}/{label}-config.yaml') or '').strip()}\n```\n")
        parts.extend(s for drv in drivers if (s := section(label, drv)))
for label, port, leg in (("hm-redact-extra", 21640, "After, ledger on"), ("hm-redact-extranl", 21644, "After, ledger off"),
                         ("bm-redact-extra", 21650, "Before, ledger on"), ("bm-redact-extranl", 21654, "Before, ledger off")):
    parts.append(f"## OCR repro, {leg} ({label}): native and default format, URL and base64 data URI documents with `no-log`, a plain and a header-redacted request, then three requests the upstream fails with a 400 (`no-log`, plain, header-redacted)\n\n"
                 f"```text\n$ bash <rig>/q-ocr_repros.sh {port} {label} <rig>/q-{label}/ocr_repro.out   # runs ocr_repro.sh nine times\n"
                 + (read(f"{RAW}/{label}-ocr_repro.out") or "").strip() + "\n```\n")
    parts.append(f"## Gemini-format generateContent repro, {leg} ({label}): gem-flash `no-log`, plain, header-redacted, then the invalid-key deployments `no-log`, plain, header-redacted\n\n"
                 f"```text\n$ bash <rig>/q-gem_repros.sh {port} {label} <rig>/q-{label}/gem_repro.out   # runs gem_repro.sh six times\n"
                 + (read(f"{RAW}/{label}-gem_repro.out") or "").strip() + "\n```\n")
for title, name in (("Failed OCR and Gemini-format plain and header-redacted twins, base against head, ledger on and off", "fg-compare-mac.txt"),
                    ("Client-facing comparison and response `_hidden_params`, base against head, ledger on and off", "client-compare-mac.txt"),
                    ("Every table row that differs between base and head outside per-call values, ledger on and off", "compare-base-head-mac.txt"),
                    ("Every table row that differs between the previous head 65202f51490 (VM) and this head (Mac)", "compare-h9-h10.txt"),
                    ("No-log cells holding a marker on the head proxies (the gemini_ cases are the adapter route, which ignores no-log on base too, and cache_plain_hit_after_nolog is a plain request)", "nolog-scan.txt"),
                    ("Burst summary (Mac)", "burst-summary-mac.txt")):
    txt = read(f"{M}/{name}")
    if txt:
        parts.append(f"## {title}\n\n```text\n{txt.strip()}\n```\n")
open(OUT, "w").write("\n".join(parts))
print(OUT, len("\n".join(parts)), "chars")

import { describe, expect, it } from "vitest";
import i18n from "@/i18n/i18n";
import { accountStatus } from "./discoveryRows";
import type { Source } from "./discoveryTypes";

const now = Date.parse("2026-01-02T00:00:00Z");
const ago = (minutes: number) => new Date(now - minutes * 60_000).toISOString();
const finance: Source = {
  source_id: "finance",
  provider: "azure_foundry",
  account: "contoso",
  region: null,
  project: "finance",
  name: "Finance",
  credential_name: "azure-discovery",
  scope: "contoso/finance",
  state: "active",
  revision: 4,
  inventory_revision: 1,
  due: "2026-01-01T00:00:00Z",
  attempted: "2026-01-01T00:00:00Z",
  successful_finish: ago(5),
  result: "succeeded",
  error: null,
  eligible: null,
  retry_after: null,
  scanning: false,
  stale: null,
};

describe("account status", () => {
  const failed = (error: string) => ({ result: "failed", error, stale: "failed" });
  const early = "2026-01-01T14:01:00Z";
  const retry = "2026-01-01T14:05:00Z";
  const at = new Date(retry).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });

  it.each([
    [{}, "Scanned 5 min ago"],
    [{ stale: "overdue" }, "Scanned 5 min ago"],
    [{ stale: "awaiting_resume" }, "Scanned 5 min ago"],
    [{ stale: "stopped" }, "Scanned 5 min ago"],
    [{ successful_finish: ago(130) }, "Scanned 2 h ago"],
    [{ successful_finish: ago(3 * 24 * 60) }, "Scanned 3 d ago"],
    [{ result: null, successful_finish: null, stale: "never_scanned" }, "Not scanned yet"],
    [{ result: "cancelled", stale: "cancelled" }, "Scan cancelled"],
    [{ state: "paused", stale: "paused" }, "Paused"],
    [{ ...failed("limit"), state: "paused" }, "Paused: too many agents"],
    [{ ...failed("crash"), state: "paused" }, "Paused: scan keeps crashing"],
    [{ ...failed("denied"), state: "paused" }, "Paused"],
    [failed("denied"), "Access denied"],
    [{ ...failed("throttled"), retry_after: retry }, `Rate limited, retrying at ${at}`],
    [{ ...failed("throttled"), retry_after: early, eligible: retry }, `Rate limited, retrying at ${at}`],
    [failed("timeout"), "Scan timed out"],
    [failed("invalid"), "Unreadable reply from the cloud"],
    [failed("scope"), "Account or project not found"],
    [failed("limit"), "Too many agents"],
    [failed("crash"), "Scan crashed"],
    [failed("internal"), "Gateway error"],
    [failed("transient"), "Cloud unavailable"],
  ])("describes an account that is %j as %s", (over, words) => {
    expect(accountStatus({ ...finance, ...over } as Source, false, now, i18n.t).text).toBe(words);
  });

  it("says Scanning while a scan is running, whatever came before", () => {
    expect(accountStatus({ ...finance, state: "paused" }, true, now, i18n.t).text).toBe("Scanning");
  });
});

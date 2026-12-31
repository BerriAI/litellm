import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { registerBaseUrlGetter } from "@/lib/http/runtime";
import type { components } from "@/lib/http/schema";
import {
  chooseSelectOption,
  jsonResponse,
  renderWithProviders,
  screen,
  testQueryClient,
  waitFor,
} from "@/../tests/test-utils";
import { CollectionRules } from "./CollectionRules";

type Rule = components["schemas"]["EntityRule"];

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "dashboard-session", userRole: "Admin", isViewOnly: false }),
}));

const rule = (kind: Rule["kind"], id: string, name: string, setting: boolean | null): Rule => ({
  kind,
  id,
  name,
  setting,
  effective: { enabled: setting ?? false, source: setting === null ? "gateway" : kind },
});

const network = vi.fn<typeof fetch>();
let stored: Rule[] = [];

const requestOf = (input: RequestInfo | URL, init?: RequestInit) => {
  const request = input instanceof Request ? input : new Request(new URL(String(input), "http://localhost"), init);
  return { request, url: new URL(request.url) };
};

const changes = async () =>
  Promise.all(
    network.mock.calls
      .map(([input, init]) => requestOf(input, init).request)
      .filter((request) => request.method !== "GET")
      .map(async (request) => [request.method, new URL(request.url).pathname, await request.clone().json()]),
  );

beforeEach(() => {
  stored = [];
  network.mockReset();
  network.mockImplementation(async (input, init) => {
    const { request, url } = requestOf(input, init);
    if (request.method !== "GET") return jsonResponse({});
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const limit = Number(url.searchParams.get("limit") ?? 25);
    return jsonResponse(stored.slice(offset, offset + limit));
  });
  vi.stubGlobal("fetch", network);
  registerBaseUrlGetter(() => "http://localhost");
});

afterEach(() => {
  testQueryClient.clear();
  registerBaseUrlGetter(() => "");
  vi.unstubAllGlobals();
});

describe("Lens collection rules", () => {
  it("lists every key, team, user, and organization that has its own setting", async () => {
    stored = [
      rule("organization", "org-1", "Acme", true),
      rule("team", "team-on", "Research", true),
      rule("user", "member", "member@example.com", false),
      rule("key", "key-off", "Batch job", false),
    ];
    renderWithProviders(<CollectionRules managed />);

    expect(await screen.findByRole("row", { name: /Acme Organization On/ })).toBeVisible();
    expect(screen.getByRole("row", { name: /Research Team On/ })).toBeVisible();
    expect(screen.getByRole("row", { name: /member@example.com User Off/ })).toBeVisible();
    expect(screen.getByRole("row", { name: /Batch job Virtual key Off/ })).toBeVisible();
  });

  it("saves a key and a team on their own switch and a user as a gateway rule", async () => {
    const user = userEvent.setup();
    stored = [
      rule("team", "team-on", "Research", true),
      rule("user", "member", "member@example.com", false),
      rule("key", "key-off", "Batch job", false),
    ];
    renderWithProviders(<CollectionRules managed />);

    await chooseSelectOption(
      user,
      await screen.findByRole("combobox", { name: "Collection rule for Batch job" }),
      "On",
    );
    await waitFor(async () => expect(await changes()).toHaveLength(1));
    await chooseSelectOption(user, screen.getByRole("combobox", { name: "Collection rule for Research" }), "Inherit");
    await waitFor(async () => expect(await changes()).toHaveLength(2));
    await chooseSelectOption(
      user,
      screen.getByRole("combobox", { name: "Collection rule for member@example.com" }),
      "Inherit",
    );

    await waitFor(async () =>
      expect(await changes()).toEqual([
        ["POST", "/key/update", { key: "key-off", lens_enabled: true }],
        ["PATCH", "/team/team-on", { metadata: { lens_enabled: null } }],
        ["PUT", "/lens/collection/rules/user/member", { enabled: null }],
      ]),
    );
  });

  it("returns to the previous page when the last rule on a page is removed", async () => {
    const user = userEvent.setup();
    stored = Array.from({ length: 26 }, (_, index) =>
      rule("user", `user-${index}`, `person-${String(index).padStart(2, "0")}@example.com`, true),
    );
    network.mockImplementation(async (input, init) => {
      const { request, url } = requestOf(input, init);
      if (request.method !== "GET") {
        stored = stored.filter((row) => !url.pathname.endsWith(`/${row.id}`));
        return jsonResponse({});
      }
      const offset = Number(url.searchParams.get("offset") ?? 0);
      return jsonResponse(stored.slice(offset, offset + Number(url.searchParams.get("limit") ?? 25)));
    });
    renderWithProviders(<CollectionRules managed />);

    await screen.findByRole("row", { name: /person-00@example.com/ });
    await user.click(screen.getByRole("button", { name: "Next" }));
    const last = await screen.findByRole("combobox", { name: "Collection rule for person-25@example.com" });
    await chooseSelectOption(user, last, "Inherit");

    expect(await screen.findByRole("row", { name: /person-00@example.com/ })).toBeVisible();
    expect(screen.queryByText("No exceptions. The gateway default applies.")).not.toBeInTheDocument();
  });
});

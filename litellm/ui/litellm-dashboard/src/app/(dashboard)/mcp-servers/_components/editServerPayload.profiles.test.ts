import { describe, expect, it } from "vitest";
import { PROFILE_KIND, draftFromProfile, newProfileDraft } from "./additionalAuthProfiles";
import { buildEditServerPayload, type EditServerFormValues, type EditServerUiState } from "./editServerPayload";
import { baseUi } from "./editServerPayload.differential.cases";

const values: EditServerFormValues = {
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  auth_type: "none",
};

const build = (ui: Partial<EditServerUiState> = {}) => buildEditServerPayload(values, { ...baseUi, ...ui });

const payloadOf = (result: ReturnType<typeof build>) => {
  expect(result.kind).toBe("ok");
  if (result.kind !== "ok") throw new Error("unreachable");
  return result.payload;
};

const added = { ...newProfileDraft(), id: "wiki-bots", kind: PROFILE_KIND.TOKEN, authentication_token: "tok" };

describe("buildEditServerPayload additional_auth", () => {
  it.each([
    ["is absent", {}],
    ["is null", { additionalAuth: null }],
  ])("leaves the key out when the profile state %s, so the stored ones stay", (_name, ui) => {
    expect(Object.keys(payloadOf(build(ui)))).not.toContain("additional_auth");
  });

  it("sends the edited list, which replaces the stored profiles", () => {
    expect(payloadOf(build({ additionalAuth: [added] })).additional_auth).toEqual([
      { id: "wiki-bots", auth_type: "token", authentication_token: "tok" },
    ]);
  });

  it("sends a stored profile without its secret when the admin did not retype it", () => {
    const stored = draftFromProfile({ id: "wiki-bots", auth_type: "api_key" });
    expect(payloadOf(build({ additionalAuth: [stored, { ...added, id: "new-bots" }] })).additional_auth).toEqual([
      { id: "wiki-bots", auth_type: "api_key" },
      { id: "new-bots", auth_type: "token", authentication_token: "tok" },
    ]);
  });

  it("sends an empty list when the admin removed every profile", () => {
    expect(payloadOf(build({ additionalAuth: [] })).additional_auth).toEqual([]);
  });

  it("refuses ids that collide ignoring case, naming the first one", () => {
    expect(build({ additionalAuth: [added, { ...added, id: "WIKI-bots" }] })).toEqual({
      kind: "invalid_additional_auth",
      profileId: "wiki-bots",
    });
  });

  it("refuses a stored profile whose token URL changed without new credentials", () => {
    const savedProfile = {
      id: "bots",
      auth_type: "oauth2",
      oauth2_flow: "client_credentials",
      token_url: "https://a.example.com/token",
    } as const;
    const stored = draftFromProfile(savedProfile);
    const moved = { ...stored, token_url: "https://b.example.com/token" };
    expect(build({ additionalAuth: [moved] })).toEqual({ kind: "invalid_additional_auth", profileId: "bots" });
  });
});

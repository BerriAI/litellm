import { describe, expect, it } from "vitest";
import type { AdditionalAuthProfile } from "@/components/mcp_tools/types";
import {
  PROFILE_KIND,
  additionalAuthEntry,
  draftFromProfile,
  draftToProfile,
  draftsWithoutSecrets,
  newProfileDraft,
  profilesAllowedFor,
  sameProfileDrafts,
  type AdditionalAuthDraft,
} from "./additionalAuthProfiles";

const TOKEN_URL = "https://auth.example.com/token";

const clientCredentials = (overrides: Partial<AdditionalAuthDraft> = {}): AdditionalAuthDraft => ({
  ...newProfileDraft(),
  id: "tickets-bots",
  client_id: "bot-app",
  client_secret: "s3cret",
  token_url: TOKEN_URL,
  ...overrides,
});

const staticToken = (overrides: Partial<AdditionalAuthDraft> = {}): AdditionalAuthDraft => ({
  ...newProfileDraft(),
  id: "wiki-bots",
  kind: PROFILE_KIND.BEARER_TOKEN,
  authentication_token: "tok",
  ...overrides,
});

const savedOauth: AdditionalAuthProfile = {
  id: "tickets-bots",
  auth_type: "oauth2",
  oauth2_flow: "client_credentials",
  token_url: TOKEN_URL,
  scopes: ["read", "write"],
  token_endpoint_auth_method: "client_secret_post",
};

const savedToken: AdditionalAuthProfile = { id: "wiki-bots", auth_type: "bearer_token" };


describe("draftToProfile", () => {
  it("sends a client-credentials profile as oauth2 with the client_credentials flow", () => {
    const draft = clientCredentials({
      scopes: " read  write\nadmin ",
      token_endpoint_auth_method: "client_secret_post",
    });
    const sent = {
      id: "tickets-bots",
      auth_type: "oauth2",
      oauth2_flow: "client_credentials",
      client_id: "bot-app",
      client_secret: "s3cret",
      token_url: TOKEN_URL,
      scopes: ["read", "write", "admin"],
      token_endpoint_auth_method: "client_secret_post",
    };
    expect(draftToProfile(draft)).toEqual(sent);
  });

  it("sends a static profile with only its token", () => {
    expect(draftToProfile(staticToken({ client_id: "ignored", token_url: "ignored" }))).toEqual({
      id: "wiki-bots",
      auth_type: "bearer_token",
      authentication_token: "tok",
    });
  });

  it("sends secrets exactly as typed and trims the identifiers around them", () => {
    const oauth = draftToProfile(
      clientCredentials({ client_id: " bot-app ", client_secret: " s3cret ", token_url: ` ${TOKEN_URL} ` }),
    );
    expect(oauth).toMatchObject({ client_id: "bot-app", client_secret: " s3cret ", token_url: TOKEN_URL });
    expect(draftToProfile(staticToken({ authentication_token: " tok " }))).toMatchObject({
      authentication_token: " tok ",
    });
  });

  it("trims the token endpoint auth method before matching it", () => {
    const profile = draftToProfile(clientCredentials({ token_endpoint_auth_method: " client_secret_post " }));
    expect(profile).toMatchObject({ token_endpoint_auth_method: "client_secret_post" });
  });

  it("leaves blank optional settings out of a new profile", () => {
    const profile = draftToProfile(clientCredentials({ scopes: "  ", token_endpoint_auth_method: "" }));
    expect(Object.keys(profile)).not.toContain("scopes");
    expect(Object.keys(profile)).not.toContain("token_endpoint_auth_method");
  });

  it("states emptied settings of a stored profile, since an omitted one is kept by the server", () => {
    const draft = { ...draftFromProfile(savedOauth), scopes: "", token_endpoint_auth_method: "" };
    expect(draftToProfile(draft)).toMatchObject({ scopes: [], token_endpoint_auth_method: null });
  });
});


describe("draftFromProfile", () => {
  it("never carries a secret from a loaded profile into the draft", () => {
    const loaded = { ...savedOauth, client_id: "leaked", client_secret: "leaked" } as AdditionalAuthProfile;
    const draft = draftFromProfile(loaded);
    expect([draft.client_id, draft.client_secret, draft.authentication_token]).toEqual(["", "", ""]);
    expect(draft).toMatchObject({ kind: "client_credentials", scopes: "read write", saved: { token_url: TOKEN_URL } });
  });

  it("keeps a saved scope that contains a comma when the profile is saved again", () => {
    const draft = draftFromProfile({ ...savedOauth, scopes: ["read:tickets,wiki", "write"] });
    expect(draftToProfile(draft)).toMatchObject({ scopes: ["read:tickets,wiki", "write"] });
  });

  it.each([
    [
      "an unchanged OAuth profile",
      savedOauth,
      {
        id: "tickets-bots",
        auth_type: "oauth2",
        oauth2_flow: "client_credentials",
        token_url: TOKEN_URL,
        scopes: ["read", "write"],
        token_endpoint_auth_method: "client_secret_post",
      },
    ],
    ["an unchanged static profile", savedToken, { id: "wiki-bots", auth_type: "bearer_token" }],
  ])("resends %s without any secret so the stored one is kept", (_name, profile, sent) => {
    expect(draftToProfile(draftFromProfile(profile))).toEqual(sent);
  });
});


describe("a stored profile keeps its secrets unless the admin types one", () => {
  const stored = draftFromProfile(savedOauth);

  it.each([
    ["only the secret retyped", { client_secret: "rotated" }, { client_secret: "rotated" }, ["client_id"]],
    ["only the client id retyped", { client_id: "bot-2" }, { client_id: "bot-2" }, ["client_secret"]],
    ["nothing retyped", {}, {}, ["client_id", "client_secret"]],
  ])("%s", (_name, edit, sent, absent) => {
    const profile = draftToProfile({ ...stored, ...edit });
    expect(profile).toMatchObject(sent);
    absent.forEach((field) => expect(Object.keys(profile)).not.toContain(field));
  });
});


describe("sameProfileDrafts", () => {
  const loaded = [draftFromProfile(savedOauth), draftFromProfile(savedToken)];

  it("sees no change in a copy with new row keys", () => {
    expect(
      sameProfileDrafts(
        loaded,
        loaded.map((draft) => ({ ...draft, rowKey: "other" })),
      ),
    ).toBe(true);
  });

  it("sees no change once a typed secret is erased again", () => {
    expect(sameProfileDrafts(loaded, [{ ...loaded[0], client_secret: "" }, loaded[1]])).toBe(true);
  });

  it.each([
    ["a retyped secret", [{ ...loaded[0], client_secret: "rotated" }, loaded[1]]],
    ["a removed profile", [loaded[0]]],
    ["an added profile", [...loaded, staticToken()]],
    ["an edited scope", [{ ...loaded[0], scopes: "read" }, loaded[1]]],
  ])("sees %s", (_name, edited) => {
    expect(sameProfileDrafts(loaded, edited)).toBe(false);
  });
});


describe("draftsWithoutSecrets", () => {
  it("blanks every secret field and keeps the rest, so a restored form never holds credentials", () => {
    const [redacted] = draftsWithoutSecrets([clientCredentials({ authentication_token: "t" })]);
    expect([redacted.client_id, redacted.client_secret, redacted.authentication_token]).toEqual(["", "", ""]);
    expect(redacted).toMatchObject({ id: "tickets-bots", token_url: TOKEN_URL });
  });
});


describe("additionalAuthEntry", () => {
  it.each([
    ["null", null],
    ["undefined", undefined],
  ])("adds no key for %s, so the stored profiles stay", (_name, drafts) => {
    expect(Object.keys(additionalAuthEntry(drafts))).toEqual([]);
  });

  it("sends an empty list, which removes the stored profiles", () => {
    expect(additionalAuthEntry([])).toEqual({ additional_auth: [] });
  });

  it("sends the built profiles", () => {
    expect(additionalAuthEntry([staticToken()])).toEqual({
      additional_auth: [{ id: "wiki-bots", auth_type: "bearer_token", authentication_token: "tok" }],
    });
  });
});


describe("profilesAllowedFor", () => {
  it.each([
    ["an http server", "http", false, true],
    ["an sse server", "sse", false, true],
    ["a stdio server", "stdio", false, false],
    ["an OpenAPI-backed server", "openapi", false, false],
    ["a bring-your-own-key server", "http", true, false],
    ["a server with no transport yet", undefined, false, false],
  ])("for %s the answer is %s", (_name, transport, isByok, expected) => {
    expect(profilesAllowedFor(transport, isByok)).toBe(expected);
  });
});

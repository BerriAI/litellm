import { describe, expect, it } from "vitest";
import { oauthClientMissingError } from "./oauthClientMissing";

describe("oauthClientMissingError", () => {
  it("carries the gateway's own explanation", () => {
    const body = { detail: { error: "oauth_client_missing", error_description: "github needs an OAuth client" } };
    expect(oauthClientMissingError(body)?.message).toBe("github needs an OAuth client");
  });

  it.each([null, {}, { detail: "Not found" }, { detail: { error: "invalid_client" } }])(
    "ignores every other failure",
    (body) => {
      expect(oauthClientMissingError(body)).toBeNull();
    },
  );
});

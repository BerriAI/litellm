import { keyConfiguration, modelConfiguration, modelIdentifier, targetSelection } from "./fleetConfiguration";

function form(fields: Record<string, string>) {
  const data = new FormData();
  Object.entries(fields).forEach(([key, value]) => data.set(key, value));
  return data;
}

describe("fleet configuration validation", () => {
  it("returns a value or a tagged error for target selection and model IDs", () => {
    expect(targetSelection(form({}))).toEqual({ ok: false, error: "selectTargets" });
    expect(modelIdentifier(form({ id: "-invalid" }))).toEqual({ ok: false, error: "invalidModelId" });
    expect(modelIdentifier(form({ id: " model-1 " }))).toEqual({ ok: true, value: "model-1" });
  });

  it("returns model JSON and rate errors without throwing", () => {
    const fields = { name: "chat", parameters: '{"model":"openai/mock"}', dataplanes: "east" };
    expect(modelConfiguration(form({ ...fields, parameters: "{" }))).toEqual({ ok: false, error: "invalidParameters" });
    expect(modelConfiguration(form({ ...fields, tpm: "-1" }))).toEqual({ ok: false, error: "invalidLimit" });
  });

  it("preserves empty model lists, zero and explicit null for keys", () => {
    expect(keyConfiguration(form({ dataplanes: "east" }))).toEqual({ ok: false, error: "keyNeedsLimits" });
    const fields = { dataplanes: "east", models: "[]", tpm: "0", rpm: "null" };
    expect(keyConfiguration(form(fields))).toEqual({
      ok: true,
      value: { dataplanes: ["east"], models: [], tpm_limit: 0, rpm_limit: null, max_budget: undefined },
    });
  });
});

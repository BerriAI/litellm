import React, { useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import {
  ModelRateLimitEditor,
  type ModelRateLimitEntry,
  modelLimitsToRows,
  modelRowsToLimits,
  perModelLimitOptions,
  sameModelLimits,
} from "./ModelRateLimitEditor";

const row = (model: string | null, tpm: number | null, rpm: number | null, id = "r1"): ModelRateLimitEntry => ({
  id,
  model,
  tpm_limit: tpm,
  rpm_limit: rpm,
});

function Harness({
  initial,
  onValue,
}: {
  initial: ModelRateLimitEntry[];
  onValue: (rows: ModelRateLimitEntry[]) => void;
}) {
  const [rows, setRows] = useState(initial);
  return (
    <ModelRateLimitEditor
      value={rows}
      availableModels={["gpt-5", "claude-opus"]}
      onChange={(next) => {
        setRows(next);
        onValue(next);
      }}
    />
  );
}

describe("modelRowsToLimits", () => {
  it("should split rows into separate TPM and RPM maps keyed by model", () => {
    expect(modelRowsToLimits([row("gpt-5", 1000, 5), row("claude-opus", null, 7, "r2")])).toStrictEqual({
      model_tpm_limit: { "gpt-5": 1000 },
      model_rpm_limit: { "gpt-5": 5, "claude-opus": 7 },
    });
  });

  it("should keep a limit of zero and drop rows without a model", () => {
    expect(modelRowsToLimits([row("gpt-5", null, 0), row(null, 10, 10, "r2")])).toStrictEqual({
      model_tpm_limit: {},
      model_rpm_limit: { "gpt-5": 0 },
    });
  });
});

describe("modelLimitsToRows", () => {
  it("should merge the stored TPM and RPM maps into one row per model", () => {
    const rows = modelLimitsToRows({ "gpt-5": 1000 }, { "gpt-5": 5, "claude-opus": 7 });
    expect(rows.map(({ model, tpm_limit, rpm_limit }) => ({ model, tpm_limit, rpm_limit }))).toStrictEqual([
      { model: "gpt-5", tpm_limit: 1000, rpm_limit: 5 },
      { model: "claude-opus", tpm_limit: null, rpm_limit: 7 },
    ]);
  });

  it("should return no rows when the key has no stored limits", () => {
    expect(modelLimitsToRows(undefined, null)).toStrictEqual([]);
  });

  it("should round trip through modelRowsToLimits", () => {
    const stored = { model_tpm_limit: { "gpt-5": 1000 }, model_rpm_limit: { "gpt-5": 5, "claude-opus": 7 } };
    expect(modelRowsToLimits(modelLimitsToRows(stored.model_tpm_limit, stored.model_rpm_limit))).toStrictEqual(stored);
  });
});

describe("sameModelLimits", () => {
  const stored = { model_tpm_limit: { "gpt-5": 1000 }, model_rpm_limit: { "gpt-5": 5 } };

  it("should treat maps with the same models and limits as equal", () => {
    expect(sameModelLimits(stored, { model_tpm_limit: { "gpt-5": 1000 }, model_rpm_limit: { "gpt-5": 5 } })).toBe(true);
  });

  it.each([
    ["a changed limit", { model_tpm_limit: { "gpt-5": 1000 }, model_rpm_limit: { "gpt-5": 6 } }],
    ["a removed model", { model_tpm_limit: { "gpt-5": 1000 }, model_rpm_limit: {} }],
    ["an added model", { model_tpm_limit: { "gpt-5": 1000, "claude-opus": 1 }, model_rpm_limit: { "gpt-5": 5 } }],
  ])("should detect %s", (_label, edited) => {
    expect(sameModelLimits(stored, edited)).toBe(false);
  });
});

describe("perModelLimitOptions", () => {
  it("should only offer concrete model names", () => {
    expect(perModelLimitOptions(["all-team-models", "all-proxy-models", "openai/*", "gpt-5"])).toStrictEqual(["gpt-5"]);
  });
});

describe("ModelRateLimitEditor", () => {
  it("should show the stored limits of a row", () => {
    render(<Harness initial={[row("gpt-5", 1000, 5)]} onValue={() => undefined} />);
    expect(screen.getByRole("spinbutton", { name: "Model TPM limit" })).toHaveValue(1000);
    expect(screen.getByRole("spinbutton", { name: "Model RPM limit" })).toHaveValue(5);
  });

  it("should record a typed RPM limit as a number and a cleared one as null", () => {
    const seen: ModelRateLimitEntry[][] = [];
    render(<Harness initial={[row("gpt-5", null, null)]} onValue={(rows) => seen.push(rows)} />);

    fireEvent.change(screen.getByRole("spinbutton", { name: "Model RPM limit" }), { target: { value: "5" } });
    expect(seen.at(-1)?.[0].rpm_limit).toBe(5);

    fireEvent.change(screen.getByRole("spinbutton", { name: "Model RPM limit" }), { target: { value: "" } });
    expect(seen.at(-1)?.[0].rpm_limit).toBeNull();
  });

  it("should add an empty row and remove only the chosen row", async () => {
    const user = userEvent.setup();
    const seen: ModelRateLimitEntry[][] = [];
    render(
      <Harness
        initial={[row("gpt-5", null, 5), row("claude-opus", null, 7, "r2")]}
        onValue={(rows) => seen.push(rows)}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Add Model Limit" }));
    expect(seen.at(-1)).toHaveLength(3);
    expect(seen.at(-1)?.[2]).toMatchObject({ model: null, tpm_limit: null, rpm_limit: null });

    await user.click(screen.getAllByRole("button", { name: "Remove model limit" })[0]);
    expect(seen.at(-1)?.map((entry) => entry.model)).toStrictEqual(["claude-opus", null]);
  });
});

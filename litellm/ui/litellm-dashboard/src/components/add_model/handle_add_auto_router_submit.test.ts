import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  type AddAutoRouterValues,
  handleAddAutoRouterSubmit,
  handleAddSwitchyardSubmit,
} from "./handle_add_auto_router_submit";
import { emptySwitchyardConfig } from "./switchyard_config";

const { modelCreateCall } = vi.hoisted(() => ({ modelCreateCall: vi.fn() }));

vi.mock("../networking", () => ({ modelCreateCall }));
vi.mock("@/lib/toast", () => ({ toast: { success: vi.fn(), fromError: vi.fn() } }));

const COMPLEXITY_VALUES: AddAutoRouterValues = {
  auto_router_name: "balanced-router",
  auto_router_default_model: "small",
  model_type: "complexity_router",
  complexity_router_config: { tiers: { SIMPLE: "small", COMPLEX: "large" }, classifier_type: "heuristic" },
};

const SWITCHYARD_DRAFT = {
  name: "switchyard-router",
  config: { ...emptySwitchyardConfig(), models: { capable: "large", efficient: "small" } },
  toolSemanticsError: null,
  modelInfo: {},
};

const DUPLICATE_NAME = new Error("409: an auto router named balanced-router already exists");

const submitters = [
  {
    kind: "complexity",
    submit: (onCreated: (createdModelId: string | null) => void) =>
      handleAddAutoRouterSubmit(COMPLEXITY_VALUES, "token", vi.fn(), onCreated),
  },
  {
    kind: "switchyard",
    submit: (onCreated: (createdModelId: string | null) => void) =>
      handleAddSwitchyardSubmit(SWITCHYARD_DRAFT, "token", vi.fn(), onCreated),
  },
];

describe.each(submitters)("$kind auto router create", ({ submit }) => {
  beforeEach(() => {
    modelCreateCall.mockReset();
  });

  it("hands the created model id to the caller so it can wait for the router to be listed", async () => {
    modelCreateCall.mockResolvedValue({ model_id: "created-1", model_name: "balanced-router" });
    const onCreated = vi.fn();

    await submit(onCreated);

    expect(modelCreateCall).toHaveBeenCalledOnce();
    expect(onCreated).toHaveBeenCalledExactlyOnceWith("created-1");
  });

  it("reports no id when the create response does not carry one", async () => {
    modelCreateCall.mockResolvedValue({ model_name: "balanced-router" });
    const onCreated = vi.fn();

    await submit(onCreated);

    expect(onCreated).toHaveBeenCalledExactlyOnceWith(null);
  });

  it("does not report a create that the proxy rejected", async () => {
    modelCreateCall.mockRejectedValue(DUPLICATE_NAME);
    const onCreated = vi.fn();

    await submit(onCreated);

    expect(modelCreateCall).toHaveBeenCalledOnce();
    expect(onCreated).not.toHaveBeenCalled();
  });
});

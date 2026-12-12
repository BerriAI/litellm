import { beforeEach, describe, expect, it, vi } from "vitest";

import type { AutoRouterDeployment } from "@/app/(dashboard)/hooks/models/useModels";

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
  complexity_router_config: {
    tiers: { SIMPLE: "small", COMPLEX: "large" },
    classifier_type: "llm",
    classifier_llm_config: { model: "judge", timeout_ms: 8000 },
  },
  team_id: "team-1",
  auto_router_routing_compression: "aggressive",
};

const SWITCHYARD_DRAFT = {
  name: " switchyard-router ",
  config: { ...emptySwitchyardConfig(), models: { capable: "large", efficient: "small" } },
  toolSemanticsError: null,
  modelInfo: {},
};

// The stored row /model/new answers with: every litellm_params string is encrypted at rest.
const storedRow = (modelName: string) => ({
  model_id: "created-1",
  model_name: modelName,
  litellm_params: { model: "gAAAAB-encrypted", complexity_router_config: { tiers: "gAAAAB-encrypted" } },
  model_info: { id: "created-1" },
  created_at: "2026-12-02T04:00:00.000Z",
  created_by: "admin-user",
});

const submitters: {
  kind: string;
  submit: (onCreated: (created: AutoRouterDeployment | null) => void) => Promise<unknown>;
  expected: AutoRouterDeployment;
}[] = [
  {
    kind: "complexity",
    submit: (onCreated) => handleAddAutoRouterSubmit(COMPLEXITY_VALUES, "token", vi.fn(), onCreated),
    expected: {
      model_name: "balanced-router",
      litellm_params: {
        model: "auto_router/complexity_router",
        complexity_router_config: { tiers: { SIMPLE: "small", COMPLEX: "large" }, classifier_type: "llm" },
        complexity_router_default_model: "small",
      },
      model_info: {
        id: "created-1",
        db_model: true,
        created_at: "2026-12-02T04:00:00.000Z",
        created_by: "admin-user",
        team_id: "team-1",
      },
    },
  },
  {
    kind: "switchyard",
    submit: (onCreated) => handleAddSwitchyardSubmit(SWITCHYARD_DRAFT, "token", vi.fn(), onCreated),
    expected: {
      model_name: "switchyard-router",
      litellm_params: {
        model: "auto_router/switchyard",
        switchyard_router_config: { models: { capable: "large", efficient: "small" } },
      },
      model_info: {
        id: "created-1",
        db_model: true,
        created_at: "2026-12-02T04:00:00.000Z",
        created_by: "admin-user",
        team_id: null,
      },
    },
  },
];

describe.each(submitters)("$kind auto router create", ({ submit, expected }) => {
  beforeEach(() => {
    modelCreateCall.mockReset();
  });

  it("hands back a listable row built from the submitted display fields and the server's id", async () => {
    modelCreateCall.mockResolvedValue(storedRow(expected.model_name ?? ""));
    const onCreated = vi.fn();

    await submit(onCreated);

    expect(modelCreateCall).toHaveBeenCalledOnce();
    expect(onCreated).toHaveBeenCalledExactlyOnceWith(expected);
  });

  it("hands back no row when the create response does not carry a model id", async () => {
    modelCreateCall.mockResolvedValue({ model_name: "balanced-router" });
    const onCreated = vi.fn();

    await submit(onCreated);

    expect(onCreated).toHaveBeenCalledExactlyOnceWith(null);
  });

  it("does not report a create that the proxy rejected", async () => {
    modelCreateCall.mockRejectedValue(new Error("409: an auto router named balanced-router already exists"));
    const onCreated = vi.fn();

    await submit(onCreated);

    expect(modelCreateCall).toHaveBeenCalledOnce();
    expect(onCreated).not.toHaveBeenCalled();
  });
});

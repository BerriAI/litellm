import { beforeEach, describe, expect, it, vi } from "vitest";

import type { AutoRouterDeployment } from "@/app/(dashboard)/hooks/models/useModels";

import {
  type AddAutoRouterValues,
  handleAddAutoRouterSubmit,
  handleAddEmissarySubmit,
  handleAddSwitchyardSubmit,
} from "./handle_add_auto_router_submit";
import { emptyEmissaryConfig } from "./emissary_config";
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

const EMISSARY_DRAFT = {
  name: "emissary-coding",
  config: {
    ...emptyEmissaryConfig(),
    router_model: "emissary-model-router-shared-v4",
    models: [{ label: "claude-opus-5.5", model_group: "claude-opus", effort_routing: true }],
    default: "claude-opus-5.5",
    confidence: 0.7,
  },
  apiKey: "k",
  apiBase: "",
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
  {
    kind: "emissary",
    submit: (onCreated) => handleAddEmissarySubmit(EMISSARY_DRAFT, "token", vi.fn(), onCreated),
    expected: {
      model_name: "emissary-coding",
      litellm_params: {
        model: "auto_router/emissary",
        emissary_router_config: {
          models: [{ label: "claude-opus-5.5", model_group: "claude-opus", effort_routing: true }],
        },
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

describe("Emissary auto router create", () => {
  beforeEach(() => {
    modelCreateCall.mockReset();
  });

  it("creates the router with the typed key and resets the form", async () => {
    modelCreateCall.mockResolvedValue(storedRow("emissary-coding"));
    const resetForm = vi.fn();

    await handleAddEmissarySubmit({ ...EMISSARY_DRAFT, modelInfo: { team_id: "team-1" } }, "token", resetForm, vi.fn());

    expect(modelCreateCall).toHaveBeenCalledExactlyOnceWith("token", {
      model_name: "emissary-coding",
      litellm_params: {
        model: "auto_router/emissary",
        api_key: "k",
        emissary_router_config: {
          router_model: "emissary-model-router-shared-v4",
          models: [{ label: "claude-opus-5.5", model_group: "claude-opus", effort_routing: true }],
          default: "claude-opus-5.5",
          confidence: 0.7,
          is_zdr: true,
          timeout_ms: 3000,
          circuit_breaker_enabled: true,
          circuit_breaker_cooldown_seconds: 30,
        },
      },
      model_info: { team_id: "team-1" },
    });
    expect(resetForm).toHaveBeenCalledOnce();
  });

  it.each([
    ["a custom API base without a key", { apiKey: "", apiBase: "https://emissary.internal" }],
    ["an incomplete mapping", { config: emptyEmissaryConfig() }],
  ])("refuses %s before calling the proxy", async (_case, change) => {
    const resetForm = vi.fn();

    await handleAddEmissarySubmit({ ...EMISSARY_DRAFT, ...change }, "token", resetForm, vi.fn());

    expect(modelCreateCall).not.toHaveBeenCalled();
    expect(resetForm).not.toHaveBeenCalled();
  });
});
